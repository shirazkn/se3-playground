/// Row-major 4×4 matrix.  Element at (row, col) = m[row*4 + col].
pub type Mat4 = [f32; 16];

pub fn identity() -> Mat4 {
    [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

pub fn rot_x(deg: f32) -> Mat4 {
    let (s, c) = deg.to_radians().sin_cos();
    [
        1.0, 0.0, 0.0, 0.0,
        0.0,   c,  -s, 0.0,
        0.0,   s,   c, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

pub fn rot_y(deg: f32) -> Mat4 {
    let (s, c) = deg.to_radians().sin_cos();
    [
          c, 0.0,   s, 0.0,
        0.0, 1.0, 0.0, 0.0,
         -s, 0.0,   c, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

pub fn rot_z(deg: f32) -> Mat4 {
    let (s, c) = deg.to_radians().sin_cos();
    [
          c,  -s, 0.0, 0.0,
          s,   c, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]
}

pub fn translate(x: f32, y: f32, z: f32) -> Mat4 {
    [
        1.0, 0.0, 0.0,   x,
        0.0, 1.0, 0.0,   y,
        0.0, 0.0, 1.0,   z,
        0.0, 0.0, 0.0, 1.0,
    ]
}

/// Rotation by `deg` degrees around an arbitrary axis (ax, ay, az) — Rodrigues.
pub fn rot_axis(ax: f32, ay: f32, az: f32, deg: f32) -> Mat4 {
    let len = (ax * ax + ay * ay + az * az).sqrt();
    if len < 1e-8 {
        return identity();
    }
    let (ux, uy, uz) = (ax / len, ay / len, az / len);
    let (s, c) = deg.to_radians().sin_cos();
    let t = 1.0 - c;
    [
        t*ux*ux + c,     t*ux*uy - s*uz,  t*ux*uz + s*uy,  0.0,
        t*ux*uy + s*uz,  t*uy*uy + c,     t*uy*uz - s*ux,  0.0,
        t*ux*uz - s*uy,  t*uy*uz + s*ux,  t*uz*uz + c,     0.0,
        0.0,             0.0,             0.0,             1.0,
    ]
}

pub fn mat4_transpose(m: &Mat4) -> Mat4 {
    [
        m[0], m[4], m[8],  m[12],
        m[1], m[5], m[9],  m[13],
        m[2], m[6], m[10], m[14],
        m[3], m[7], m[11], m[15],
    ]
}

pub fn mat4_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut c = [0.0f32; 16];
    for r in 0..4 {
        for col in 0..4 {
            for k in 0..4 {
                c[r * 4 + col] += a[r * 4 + k] * b[k * 4 + col];
            }
        }
    }
    c
}

/// Efficient SE(3) inverse:  [R | t]^-1  =  [Rᵀ | -Rᵀ t]
pub fn se3_inv(m: &Mat4) -> Mat4 {
    let mut inv = [0.0f32; 16];
    for r in 0..3 {
        for c in 0..3 {
            inv[r * 4 + c] = m[c * 4 + r]; // transpose rotation block
        }
    }
    let t = [m[3], m[7], m[11]];
    for r in 0..3 {
        inv[r * 4 + 3] = -(inv[r * 4] * t[0] + inv[r * 4 + 1] * t[1] + inv[r * 4 + 2] * t[2]);
    }
    inv[15] = 1.0;
    inv
}

pub fn display(m: &Mat4) -> String {
    let mut out = String::new();
    for r in 0..4 {
        let (l, ri) = match r {
            0 => ("⎡", "⎤"),
            3 => ("⎣", "⎦"),
            _ => ("⎢", "⎥"),
        };
        let v: Vec<_> = (0..4).map(|c| format!("{:8.4}", m[r * 4 + c])).collect();
        if r < 3 {
            out.push_str(&format!("{} {} {} {} │ {} {}\n", l, v[0], v[1], v[2], v[3], ri));
        } else {
            out.push_str(&format!("{} {} {} {} │ {} {}", l, v[0], v[1], v[2], v[3], ri));
        }
    }
    out
}
