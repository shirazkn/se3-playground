use std::collections::HashMap;
use wasm_bindgen::JsCast;
use web_sys::{WebGlRenderingContext as GL, *};
use js_sys::Float32Array;
use crate::se3::Mat4;

// ── Camera ────────────────────────────────────────────────────────────────

pub struct Camera {
    pub theta:  f32,
    pub phi:    f32,
    pub radius: f32,
    pub target: [f32; 3],
}

impl Default for Camera {
    fn default() -> Self {
        Self { theta: std::f32::consts::FRAC_PI_4, phi: 1.05, radius: 6.5, target: [0.0; 3] }
    }
}

impl Camera {
    pub fn eye(&self) -> [f32; 3] {
        let (sp, cp) = (self.phi.sin(), self.phi.cos());
        let (st, ct) = (self.theta.sin(), self.theta.cos());
        [
            self.target[0] + self.radius * sp * ct,
            self.target[1] + self.radius * cp,
            self.target[2] + self.radius * sp * st,
        ]
    }

    pub fn right(&self) -> [f32; 3] {
        normalize(cross3(self.forward(), [0.0, 1.0, 0.0]))
    }

    pub fn up_dir(&self) -> [f32; 3] {
        let r = self.right();
        cross3(r, self.forward())
    }

    fn forward(&self) -> [f32; 3] {
        normalize(sub3(self.target, self.eye()))
    }

    fn view_matrix(&self) -> Mat4 {
        look_at(self.eye(), self.target, [0.0, 1.0, 0.0])
    }

    fn proj_matrix(&self, aspect: f32) -> Mat4 {
        perspective(std::f32::consts::FRAC_PI_4, aspect, 0.05, 200.0)
    }
}

// ── Renderer ──────────────────────────────────────────────────────────────

pub struct Renderer {
    gl:     GL,
    prog:   WebGlProgram,
    buf:    WebGlBuffer,
    a_pos:  u32,
    a_col:  u32,
    a_dir:  u32,
    a_side: u32,
    u_mvp:  WebGlUniformLocation,
    u_res:  WebGlUniformLocation,
    width:  i32,
    height: i32,
}

impl Renderer {
    pub fn new(canvas: &HtmlCanvasElement) -> Result<Self, String> {
        let gl = canvas
            .get_context("webgl")
            .map_err(|_| "get_context error")?
            .ok_or("WebGL not available")?
            .dyn_into::<GL>()
            .map_err(|_| "cast failed")?;

        let prog   = compile_program(&gl)?;
        let buf    = gl.create_buffer().ok_or("create_buffer failed")?;
        let a_pos  = gl.get_attrib_location(&prog, "aPos")  as u32;
        let a_col  = gl.get_attrib_location(&prog, "aCol")  as u32;
        let a_dir  = gl.get_attrib_location(&prog, "aDir")  as u32;
        let a_side = gl.get_attrib_location(&prog, "aSide") as u32;
        let u_mvp  = gl.get_uniform_location(&prog, "uMVP").ok_or("uMVP not found")?;
        let u_res  = gl.get_uniform_location(&prog, "uRes").ok_or("uRes not found")?;

        gl.enable(GL::DEPTH_TEST);
        gl.depth_func(GL::LEQUAL);
        gl.enable(GL::BLEND);
        gl.blend_func(GL::SRC_ALPHA, GL::ONE_MINUS_SRC_ALPHA);

        Ok(Self {
            gl, prog, buf,
            a_pos, a_col, a_dir, a_side,
            u_mvp, u_res,
            width:  canvas.width()  as i32,
            height: canvas.height() as i32,
        })
    }

    pub fn render(&self, poses: &HashMap<String, Mat4>, cam: &Camera) {
        let gl = &self.gl;
        gl.viewport(0, 0, self.width, self.height);
        gl.clear_color(0.048, 0.052, 0.064, 1.0);
        gl.clear(GL::COLOR_BUFFER_BIT | GL::DEPTH_BUFFER_BIT);

        let mut verts: Vec<f32> = Vec::new();
        build_grid(&mut verts);
        let has_visible = poses.iter().any(|(k, _)| !k.starts_with('_'));
        if !has_visible {
            build_frame(&mut verts, &crate::se3::identity());
        }

        let mut sorted: Vec<_> = poses.iter().collect();
        sorted.sort_by_key(|(k, _)| k.as_str());
        for (k, mat) in sorted { if !k.starts_with('_') { build_frame(&mut verts, mat); } }

        let n = (verts.len() / 10) as i32;
        if n == 0 { return; }

        let arr = Float32Array::from(verts.as_slice());
        gl.use_program(Some(&self.prog));
        gl.uniform2f(Some(&self.u_res), self.width as f32, self.height as f32);
        gl.bind_buffer(GL::ARRAY_BUFFER, Some(&self.buf));
        gl.buffer_data_with_array_buffer_view(GL::ARRAY_BUFFER, &arr, GL::DYNAMIC_DRAW);

        // Vertex layout: [pos.xyz, col.rgb, dir.xyz, side] = 10 × f32 = 40 bytes
        const S: i32 = 40;
        gl.enable_vertex_attrib_array(self.a_pos);
        gl.vertex_attrib_pointer_with_i32(self.a_pos,  3, GL::FLOAT, false, S,  0);
        gl.enable_vertex_attrib_array(self.a_col);
        gl.vertex_attrib_pointer_with_i32(self.a_col,  3, GL::FLOAT, false, S, 12);
        gl.enable_vertex_attrib_array(self.a_dir);
        gl.vertex_attrib_pointer_with_i32(self.a_dir,  3, GL::FLOAT, false, S, 24);
        gl.enable_vertex_attrib_array(self.a_side);
        gl.vertex_attrib_pointer_with_i32(self.a_side, 1, GL::FLOAT, false, S, 36);

        let view = cam.view_matrix();
        let proj = cam.proj_matrix(self.width as f32 / self.height as f32);
        let mvp  = crate::se3::mat4_transpose(&crate::se3::mat4_mul(&proj, &view));
        gl.uniform_matrix4fv_with_f32_array(Some(&self.u_mvp), false, &mvp);
        gl.draw_arrays(GL::TRIANGLES, 0, n);
    }
}

// ── Geometry ──────────────────────────────────────────────────────────────

fn build_grid(verts: &mut Vec<f32>) {
    let col = [0.12f32, 0.14, 0.19];
    let y = -0.003; // sit just below y=0 to avoid z-fighting with frame axes
    for i in -10_i32..=10 {
        let x = i as f32;
        push_line(verts, [x, y, -10.0], [x,  y, 10.0], col, col);
        push_line(verts, [-10.0, y, x], [10.0, y, x],  col, col);
    }
}

fn build_frame(verts: &mut Vec<f32>, mat: &Mat4) {
    let o  = xform(mat, [0.0, 0.0, 0.0]);
    let xe = xform(mat, [1.0, 0.0, 0.0]);
    let ye = xform(mat, [0.0, 1.0, 0.0]);
    let ze = xform(mat, [0.0, 0.0, 1.0]);
    let xc = [0.96f32, 0.44, 0.44];
    let yc = [0.44f32, 0.90, 0.60];
    let zc = [0.44f32, 0.66, 0.98];
    let dim = 0.20_f32;
    for (tip, col) in [(xe, xc), (ye, yc), (ze, zc)] {
        let c0 = [col[0]*dim, col[1]*dim, col[2]*dim];
        push_line(verts, o, tip, c0, col);
    }
}

// Each line → 2 triangles (6 vertices), 10 floats each
fn push_line(verts: &mut Vec<f32>, a: [f32; 3], b: [f32; 3], ca: [f32; 3], cb: [f32; 3]) {
    let d = [b[0]-a[0], b[1]-a[1], b[2]-a[2]];
    pv(verts, a, ca, d, -1.0);
    pv(verts, a, ca, d,  1.0);
    pv(verts, b, cb, d,  1.0);
    pv(verts, a, ca, d, -1.0);
    pv(verts, b, cb, d,  1.0);
    pv(verts, b, cb, d, -1.0);
}

#[inline]
fn pv(verts: &mut Vec<f32>, p: [f32; 3], c: [f32; 3], d: [f32; 3], side: f32) {
    verts.extend_from_slice(&[p[0], p[1], p[2], c[0], c[1], c[2], d[0], d[1], d[2], side]);
}

fn xform(m: &Mat4, p: [f32; 3]) -> [f32; 3] {
    [
        m[0]*p[0] + m[1]*p[1] + m[2]*p[2] + m[3],
        m[4]*p[0] + m[5]*p[1] + m[6]*p[2] + m[7],
        m[8]*p[0] + m[9]*p[1] + m[10]*p[2] + m[11],
    ]
}

// ── Shaders ───────────────────────────────────────────────────────────────

fn compile_program(gl: &GL) -> Result<WebGlProgram, String> {
    let vert = r#"
        attribute vec3 aPos;
        attribute vec3 aCol;
        attribute vec3 aDir;
        attribute float aSide;
        uniform mat4 uMVP;
        uniform vec2 uRes;
        varying vec3 vCol;
        varying float vSide;
        void main() {
            vec4 clip  = uMVP * vec4(aPos, 1.0);
            vec4 clip1 = uMVP * vec4(aPos + aDir, 1.0);
            vec2 p0 = clip.xy  / clip.w;
            vec2 p1 = clip1.xy / clip1.w;
            vec2 dir2 = (p1 - p0) * uRes;
            float len = length(dir2);
            if (len > 0.0001) { dir2 /= len; } else { dir2 = vec2(1.0, 0.0); }
            vec2 perp = vec2(-dir2.y, dir2.x);
            vec2 off  = perp * aSide * 1.5 * 2.0 / uRes;
            gl_Position = vec4(clip.xy + off * clip.w, clip.zw);
            vCol  = aCol;
            vSide = aSide;
        }
    "#;
    let frag = r#"
        precision mediump float;
        varying vec3 vCol;
        varying float vSide;
        void main() {
            float a = 1.0 - smoothstep(0.5, 1.0, abs(vSide));
            gl_FragColor = vec4(vCol, a);
        }
    "#;
    let vs = compile_shader(gl, GL::VERTEX_SHADER,   vert)?;
    let fs = compile_shader(gl, GL::FRAGMENT_SHADER, frag)?;
    let prog = gl.create_program().ok_or("create_program failed")?;
    gl.attach_shader(&prog, &vs);
    gl.attach_shader(&prog, &fs);
    gl.link_program(&prog);
    if !gl.get_program_parameter(&prog, GL::LINK_STATUS).as_bool().unwrap_or(false) {
        return Err(gl.get_program_info_log(&prog).unwrap_or_default());
    }
    Ok(prog)
}

fn compile_shader(gl: &GL, kind: u32, src: &str) -> Result<WebGlShader, String> {
    let sh = gl.create_shader(kind).ok_or("create_shader failed")?;
    gl.shader_source(&sh, src);
    gl.compile_shader(&sh);
    if !gl.get_shader_parameter(&sh, GL::COMPILE_STATUS).as_bool().unwrap_or(false) {
        return Err(gl.get_shader_info_log(&sh).unwrap_or_default());
    }
    Ok(sh)
}

// ── Math helpers ─────────────────────────────────────────────────────────

fn look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> Mat4 {
    let f = normalize(sub3(target, eye));
    let r = normalize(cross3(f, up));
    let u = cross3(r, f);
    [
         r[0],  r[1],  r[2], -dot3(r, eye),
         u[0],  u[1],  u[2], -dot3(u, eye),
        -f[0], -f[1], -f[2],  dot3(f, eye),
         0.0,   0.0,   0.0,   1.0,
    ]
}

fn perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let f = 1.0 / (fov_y / 2.0).tan();
    [
        f/aspect, 0.0, 0.0,                         0.0,
        0.0,       f,  0.0,                         0.0,
        0.0,      0.0, (far+near)/(near-far),  2.0*far*near/(near-far),
        0.0,      0.0, -1.0,                        0.0,
    ]
}

pub(crate) fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0]*v[0]+v[1]*v[1]+v[2]*v[2]).sqrt().max(1e-8);
    [v[0]/len, v[1]/len, v[2]/len]
}
pub(crate) fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[0]-b[0],a[1]-b[1],a[2]-b[2]] }
pub(crate) fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 { a[0]*b[0]+a[1]*b[1]+a[2]*b[2] }
