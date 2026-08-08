use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use std::rc::Rc;
use std::cell::RefCell;
use std::collections::HashMap;

mod se3;
mod console;
mod renderer;

use renderer::{Camera, Renderer};
use se3::Mat4;
use console::MapDef;

// ── State ─────────────────────────────────────────────────────────────────

struct State {
    poses:         HashMap<String, Mat4>,
    exprs:         Vec<(String, String)>,      // (name, expr_str) for re-eval
    scalars:       HashMap<String, f32>,
    maps:          HashMap<String, MapDef>,
    slider_names:  Vec<String>,                // ordered slider names
    slider_ranges: HashMap<String, (f32, f32)>,
    unnamed_idx:   usize,                      // counter for bare-expression frames
    cam:           Camera,
    renderer:      Option<Renderer>,
    drag:          Option<(f32, f32)>,
    rdrag:         Option<(f32, f32)>,
    cmd_history:   Vec<String>,
    hist_idx:      Option<usize>,
    hist_pending:  String,                     // saved input when browsing history
}

impl State {
    fn new() -> Self {
        Self {
            poses: HashMap::new(),
            exprs: Vec::new(),
            scalars: HashMap::new(),
            maps: HashMap::new(),
            slider_names: Vec::new(),
            slider_ranges: HashMap::new(),
            unnamed_idx: 0,
            cam: Camera::default(),
            renderer: None,
            drag: None,
            rdrag: None,
            cmd_history: Vec::new(),
            hist_idx: None,
            hist_pending: String::new(),
        }
    }

    fn render(&self) {
        if let Some(r) = &self.renderer {
            r.render(&self.poses, &self.cam);
        }
    }
}

// ── Re-evaluate all stored expressions ───────────────────────────────────

fn re_eval_all(state: &mut State) {
    let names: Vec<String> = state.exprs.iter().map(|(n, _)| n.clone()).collect();
    for n in &names { state.poses.remove(n); }

    let exprs = state.exprs.clone();
    for (name, expr_str) in &exprs {
        if let Ok(mat) = console::eval_expr(expr_str, &state.poses, &state.scalars, &state.maps) {
            state.poses.insert(name.clone(), mat);
        }
    }
}

// ── Entry point ───────────────────────────────────────────────────────────

#[wasm_bindgen(start)]
pub fn run() {
    console_error_panic_hook::set_once();

    let win  = web_sys::window().expect("no window");
    let doc  = win.document().expect("no document");

    let canvas = doc
        .get_element_by_id("glcanvas").expect("#glcanvas missing")
        .dyn_into::<web_sys::HtmlCanvasElement>().expect("not a canvas");

    let input_el = doc
        .get_element_by_id("console-input").expect("#console-input missing")
        .dyn_into::<web_sys::HtmlInputElement>().expect("not an input");

    let history_el    = doc.get_element_by_id("history").expect("#history missing");
    let slider_panel  = doc.get_element_by_id("slider-panel").expect("#slider-panel missing");

    let state: Rc<RefCell<State>> = Rc::new(RefCell::new(State::new()));

    add_entry(&doc, &history_el, None, "SE(3) Playground  —  type 'help' for commands", false, true);

    setup_tabs(&doc, &input_el);
    setup_mouse(&canvas, state.clone());
    setup_keyboard(&doc, &input_el, &history_el, &slider_panel, state.clone());
    setup_scripts(&doc, &history_el, &slider_panel, state.clone());

    // Defer renderer init until layout is stable
    {
        let state = state.clone();
        let cb = Closure::once(Box::new(move || {
            let w = if canvas.client_width()  > 0 { canvas.client_width()  as u32 } else { 800 };
            let h = if canvas.client_height() > 0 { canvas.client_height() as u32 } else { 600 };
            canvas.set_width(w);
            canvas.set_height(h);
            match Renderer::new(&canvas) {
                Ok(r) => {
                    state.borrow_mut().renderer = Some(r);
                    state.borrow().render();
                }
                Err(e) => { web_sys::console::error_1(&format!("Renderer: {}", e).into()); }
            }
        }) as Box<dyn FnOnce()>);
        win.request_animation_frame(cb.as_ref().unchecked_ref()).expect("rAF failed");
        cb.forget();
    }
}

// ── DOM helpers ───────────────────────────────────────────────────────────

fn add_entry(
    doc:  &web_sys::Document,
    hist: &web_sys::Element,
    input_text: Option<&str>,
    output: &str,
    is_error: bool,
    is_info: bool,
) {
    let entry = doc.create_element("div").unwrap();
    entry.set_attribute("class", "entry").ok();

    if let Some(inp) = input_text {
        let row = doc.create_element("div").unwrap();
        row.set_attribute("class", "entry-input").ok();
        let prompt = doc.create_element("span").unwrap();
        prompt.set_attribute("class", "prompt").ok();
        prompt.set_text_content(Some("▶"));
        let text = doc.create_element("span").unwrap();
        text.set_text_content(Some(inp));
        row.append_child(&prompt).ok();
        row.append_child(&text).ok();
        entry.append_child(&row).ok();
    }

    if !output.is_empty() {
        let pre = doc.create_element("pre").unwrap();
        let cls = if is_error { "output error" } else if is_info { "output info" } else { "output" };
        pre.set_attribute("class", cls).ok();
        pre.set_text_content(Some(output));
        entry.append_child(&pre).ok();
    }

    hist.append_child(&entry).ok();
    hist.set_scroll_top(hist.scroll_height());
}

// ── Slider DOM ────────────────────────────────────────────────────────────

fn create_slider_dom(
    doc:   &web_sys::Document,
    panel: &web_sys::Element,
    name:  &str,
    min:   f32,
    max:   f32,
    init:  f32,
    state: Rc<RefCell<State>>,
) {
    let row = doc.create_element("div").unwrap();
    row.set_attribute("id",    &format!("slider-row-{}", name)).ok();
    row.set_attribute("class", "slider-row").ok();

    let label = doc.create_element("span").unwrap();
    label.set_attribute("class", "slider-label").ok();
    label.set_text_content(Some(name));

    let track = doc.create_element("input").unwrap();
    track.set_attribute("type",  "range").ok();
    track.set_attribute("class", "slider-track").ok();
    track.set_attribute("id",    &format!("slider-input-{}", name)).ok();
    track.set_attribute("min",   &min.to_string()).ok();
    track.set_attribute("max",   &max.to_string()).ok();
    track.set_attribute("value", &init.to_string()).ok();
    track.set_attribute("step",  "any").ok();

    let val_el = doc.create_element("span").unwrap();
    val_el.set_attribute("class", "slider-val").ok();
    val_el.set_attribute("id",    &format!("slider-val-{}", name)).ok();
    val_el.set_text_content(Some(&fmt_val(init)));

    // Input event handler
    let name_c   = name.to_string();
    let state_c  = state.clone();
    let doc_c    = doc.clone();
    let cb = Closure::wrap(Box::new(move |e: web_sys::Event| {
        let input = e.target()
            .and_then(|t| t.dyn_into::<web_sys::HtmlInputElement>().ok());
        if let Some(input) = input {
            let val = input.value_as_number() as f32;
            // Update value display
            if let Some(el) = doc_c.get_element_by_id(&format!("slider-val-{}", name_c)) {
                el.set_text_content(Some(&fmt_val(val)));
            }
            {
                let mut s = state_c.borrow_mut();
                s.scalars.insert(name_c.clone(), val);
                re_eval_all(&mut s);
            }
            state_c.borrow().render();
        }
    }) as Box<dyn FnMut(web_sys::Event)>);
    track.add_event_listener_with_callback("input", cb.as_ref().unchecked_ref()).unwrap();
    cb.forget();

    row.append_child(&label).ok();
    row.append_child(&track).ok();
    row.append_child(&val_el).ok();
    panel.append_child(&row).ok();
}

fn fmt_val(v: f32) -> String {
    if v.abs() >= 100.0 { format!("{:.1}", v) }
    else if v.abs() >= 10.0 { format!("{:.2}", v) }
    else { format!("{:.3}", v) }
}

// ── Mouse ─────────────────────────────────────────────────────────────────

fn setup_mouse(canvas: &web_sys::HtmlCanvasElement, state: Rc<RefCell<State>>) {
    {
        let state = state.clone();
        let cb = Closure::wrap(Box::new(move |e: web_sys::MouseEvent| {
            let p = (e.client_x() as f32, e.client_y() as f32);
            let mut s = state.borrow_mut();
            match e.button() { 0 => s.drag = Some(p), 2 => s.rdrag = Some(p), _ => {} }
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        canvas.add_event_listener_with_callback("mousedown", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }
    {
        let state = state.clone();
        let cb = Closure::wrap(Box::new(move |e: web_sys::MouseEvent| {
            let (x, y) = (e.client_x() as f32, e.client_y() as f32);
            let mut s = state.borrow_mut();
            if let Some((lx, ly)) = s.drag {
                s.cam.theta += (x - lx) * 0.008;
                s.cam.phi = (s.cam.phi - (y - ly) * 0.008).clamp(0.04, std::f32::consts::PI - 0.04);
                s.drag = Some((x, y));
                s.render();
            }
            if let Some((lx, ly)) = s.rdrag {
                let (dx, dy) = (x - lx, y - ly);
                let spd = s.cam.radius * 0.0015;
                let r = s.cam.right();
                let u = s.cam.up_dir();
                s.cam.target[0] += (-r[0]*dx + u[0]*dy) * spd;
                s.cam.target[1] += (-r[1]*dx + u[1]*dy) * spd;
                s.cam.target[2] += (-r[2]*dx + u[2]*dy) * spd;
                s.rdrag = Some((x, y));
                s.render();
            }
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        canvas.add_event_listener_with_callback("mousemove", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }
    {
        let state = state.clone();
        let cb = Closure::wrap(Box::new(move |_: web_sys::MouseEvent| {
            let mut s = state.borrow_mut();
            s.drag = None; s.rdrag = None;
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        canvas.add_event_listener_with_callback("mouseup", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }
    {
        let state = state.clone();
        let cb = Closure::wrap(Box::new(move |e: web_sys::WheelEvent| {
            e.prevent_default();
            let mut s = state.borrow_mut();
            s.cam.radius = (s.cam.radius * (1.0 + e.delta_y() as f32 * 0.001)).clamp(0.3, 80.0);
            s.render();
        }) as Box<dyn FnMut(web_sys::WheelEvent)>);
        canvas.add_event_listener_with_callback("wheel", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }
    {
        let cb = Closure::wrap(Box::new(|e: web_sys::MouseEvent| {
            e.prevent_default();
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        canvas.add_event_listener_with_callback("contextmenu", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }
}

// ── Keyboard ─────────────────────────────────────────────────────────────

fn setup_keyboard(
    doc:          &web_sys::Document,
    input:        &web_sys::HtmlInputElement,
    hist:         &web_sys::Element,
    slider_panel: &web_sys::Element,
    state:        Rc<RefCell<State>>,
) {
    let doc_c    = doc.clone();
    let input_c  = input.clone();
    let hist_c   = hist.clone();
    let panel_c  = slider_panel.clone();

    let cb = Closure::wrap(Box::new(move |e: web_sys::KeyboardEvent| {
        let key = e.key();

        // Arrow-key history navigation
        if key == "ArrowUp" || key == "ArrowDown" {
            e.prevent_default();
            let mut s = state.borrow_mut();
            let len = s.cmd_history.len();
            if len == 0 { return; }
            if key == "ArrowUp" {
                match s.hist_idx {
                    None    => { s.hist_pending = input_c.value(); s.hist_idx = Some(len - 1); }
                    Some(0) => {}
                    Some(i) => { s.hist_idx = Some(i - 1); }
                }
            } else {
                match s.hist_idx {
                    None => return,
                    Some(i) if i + 1 >= len => {
                        s.hist_idx = None;
                        let val = s.hist_pending.clone();
                        drop(s);
                        input_c.set_value(&val);
                        return;
                    }
                    Some(i) => { s.hist_idx = Some(i + 1); }
                }
            }
            if let Some(idx) = s.hist_idx {
                let val = s.cmd_history[idx].clone();
                drop(s);
                input_c.set_value(&val);
            }
            return;
        }

        if key != "Enter" { return; }
        let raw = input_c.value();
        let cmd = raw.trim().to_string();
        if cmd.is_empty() { return; }
        input_c.set_value("");

        {
            let mut s = state.borrow_mut();
            s.cmd_history.push(cmd.clone());
            s.hist_idx = None;
            s.hist_pending = String::new();
        }

        let result = {
            let mut s = state.borrow_mut();
            let State { ref mut poses, ref mut scalars, ref mut maps, .. } = *s;
            console::eval(&cmd, poses, scalars, maps)
        };

        // Handle slider creation
        if let Some((name, min, max, init)) = result.new_slider.clone() {
            {
                let mut s = state.borrow_mut();
                s.scalars.insert(name.clone(), init);
                if !s.slider_names.contains(&name) {
                    s.slider_names.push(name.clone());
                }
                s.slider_ranges.insert(name.clone(), (min, max));
            }
            create_slider_dom(&doc_c, &panel_c, &name, min, max, init, state.clone());
        }

        // Track assignment expressions for re-eval
        if let Some((name, expr)) = result.assignment.clone() {
            let mut s = state.borrow_mut();
            if let Some(pos) = s.exprs.iter().position(|(n, _)| n == &name) {
                s.exprs[pos].1 = expr;
            } else {
                s.exprs.push((name, expr));
            }
        }

        // Store bare-expression frame under a unique key
        if let Some(mat) = result.unnamed_mat {
            let mut s = state.borrow_mut();
            let key = format!(".{}", s.unnamed_idx);
            s.unnamed_idx += 1;
            s.poses.insert(key, mat);
        }

        // Handle deletion
        if let Some(ref deleted) = result.deleted {
            let d = deleted.clone();
            let mut s = state.borrow_mut();
            s.exprs.retain(|(n, _)| n != &d);
            if s.slider_names.contains(&d) {
                s.slider_names.retain(|n| n != &d);
                s.slider_ranges.remove(&d);
                if let Some(el) = doc_c.get_element_by_id(&format!("slider-row-{}", d)) {
                    el.remove();
                }
            }
        }

        // Update slider thumb if a scalar was directly set (t = 45)
        // Check if the command was a scalar assignment for an existing slider
        {
            let s = state.borrow();
            for sname in &s.slider_names {
                if let Some(val) = s.scalars.get(sname) {
                    let val = *val;
                    if let Some(el) = doc_c.get_element_by_id(&format!("slider-input-{}", sname)) {
                        if let Ok(input_el) = el.dyn_into::<web_sys::HtmlInputElement>() {
                            input_el.set_value(&val.to_string());
                        }
                    }
                    if let Some(el) = doc_c.get_element_by_id(&format!("slider-val-{}", sname)) {
                        el.set_text_content(Some(&fmt_val(val)));
                    }
                }
            }
        }

        // Store new user-defined map
        if let Some((name, map_def)) = result.new_map.clone() {
            state.borrow_mut().maps.insert(name, map_def);
        }

        // On clear: wipe all derived state and remove slider DOM elements
        if result.cleared {
            let mut s = state.borrow_mut();
            s.exprs.clear();
            s.maps.clear();
            s.unnamed_idx = 0;
            let snames: Vec<String> = s.slider_names.drain(..).collect();
            for sname in &snames { s.slider_ranges.remove(sname); }
            drop(s);
            for sname in &snames {
                if let Some(el) = doc_c.get_element_by_id(&format!("slider-row-{}", sname)) {
                    el.remove();
                }
            }
        }

        // Re-evaluate all expressions so slider-dependent frames stay fresh
        if !result.is_error && !result.cleared {
            re_eval_all(&mut state.borrow_mut());
        }

        add_entry(&doc_c, &hist_c, Some(&cmd), &result.output, result.is_error, result.is_info);
        state.borrow().render();
    }) as Box<dyn FnMut(web_sys::KeyboardEvent)>);

    input.add_event_listener_with_callback("keydown", cb.as_ref().unchecked_ref()).unwrap();
    cb.forget();
}

// ── Tabs ──────────────────────────────────────────────────────────────────

fn setup_tabs(doc: &web_sys::Document, console_input: &web_sys::HtmlInputElement) {
    let console_tab  = doc.get_element_by_id("tab-console").expect("#tab-console missing");
    let script_tab   = doc.get_element_by_id("tab-script").expect("#tab-script missing");
    let console_view = doc.get_element_by_id("console-view").expect("#console-view missing");
    let script_view  = doc.get_element_by_id("script-view").expect("#script-view missing");

    {
        let ct = console_tab.clone();
        let st = script_tab.clone();
        let cv = console_view.clone();
        let sv = script_view.clone();
        let inp = console_input.clone();
        let cb = Closure::wrap(Box::new(move |_: web_sys::MouseEvent| {
            ct.class_list().add_1("tab-active").ok();
            st.class_list().remove_1("tab-active").ok();
            cv.class_list().add_1("tab-view-active").ok();
            sv.class_list().remove_1("tab-view-active").ok();
            inp.focus().ok();
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        console_tab.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }
    {
        let ct = console_tab.clone();
        let st = script_tab.clone();
        let cv = console_view.clone();
        let sv = script_view.clone();
        let cb = Closure::wrap(Box::new(move |_: web_sys::MouseEvent| {
            st.class_list().add_1("tab-active").ok();
            ct.class_list().remove_1("tab-active").ok();
            sv.class_list().add_1("tab-view-active").ok();
            cv.class_list().remove_1("tab-view-active").ok();
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        script_tab.add_event_listener_with_callback("click", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }
}

// ── File download helper ──────────────────────────────────────────────────

fn download_text(doc: &web_sys::Document, content: &str, filename: &str) {
    let arr = js_sys::Array::of1(&wasm_bindgen::JsValue::from_str(content));
    let blob = match web_sys::Blob::new_with_str_sequence(&arr) {
        Ok(b) => b,
        Err(_) => return,
    };
    let url = match web_sys::Url::create_object_url_with_blob(&blob) {
        Ok(u) => u,
        Err(_) => return,
    };
    if let Ok(el) = doc.create_element("a") {
        if let Ok(a) = el.dyn_into::<web_sys::HtmlAnchorElement>() {
            a.set_href(&url);
            a.set_download(filename);
            a.click();
        }
    }
    web_sys::Url::revoke_object_url(&url).ok();
}

// ── Scripts ───────────────────────────────────────────────────────────────

const STORAGE_PREFIX: &str = "se3_script_";

fn get_storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

fn ls_get(key: &str) -> Option<String> {
    get_storage()?.get_item(key).ok()?
}

fn ls_set(key: &str, val: &str) {
    if let Some(s) = get_storage() { s.set_item(key, val).ok(); }
}

fn ls_remove(key: &str) {
    if let Some(s) = get_storage() { s.remove_item(key).ok(); }
}

fn ls_script_keys() -> Vec<String> {
    let storage = match get_storage() { Some(s) => s, None => return Vec::new() };
    let len = storage.length().unwrap_or(0);
    let mut keys = Vec::new();
    for i in 0..len {
        if let Ok(Some(k)) = storage.key(i) {
            if let Some(name) = k.strip_prefix(STORAGE_PREFIX) {
                keys.push(name.to_string());
            }
        }
    }
    keys.sort();
    keys
}

fn run_script(
    script:       &str,
    doc:          &web_sys::Document,
    hist:         &web_sys::Element,
    slider_panel: &web_sys::Element,
    state:        Rc<RefCell<State>>,
) {
    for line in script.lines() {
        let cmd = line.trim();
        if cmd.is_empty() || cmd.starts_with('%') { continue; } // % = comment

        let result = {
            let mut s = state.borrow_mut();
            let State { ref mut poses, ref mut scalars, ref mut maps, .. } = *s;
            console::eval(cmd, poses, scalars, maps)
        };

        if let Some((name, min, max, init)) = result.new_slider.clone() {
            {
                let mut s = state.borrow_mut();
                s.scalars.insert(name.clone(), init);
                if !s.slider_names.contains(&name) { s.slider_names.push(name.clone()); }
                s.slider_ranges.insert(name.clone(), (min, max));
            }
            create_slider_dom(doc, slider_panel, &name, min, max, init, state.clone());
        }
        if let Some((name, expr)) = result.assignment.clone() {
            let mut s = state.borrow_mut();
            if let Some(pos) = s.exprs.iter().position(|(n, _)| n == &name) {
                s.exprs[pos].1 = expr;
            } else {
                s.exprs.push((name, expr));
            }
        }
        if let Some((name, map_def)) = result.new_map.clone() {
            state.borrow_mut().maps.insert(name, map_def);
        }
        if let Some(mat) = result.unnamed_mat {
            let mut s = state.borrow_mut();
            let key = format!(".{}", s.unnamed_idx);
            s.unnamed_idx += 1;
            s.poses.insert(key, mat);
        }

        add_entry(doc, hist, Some(cmd), &result.output, result.is_error, result.is_info);
    }
    re_eval_all(&mut state.borrow_mut());
    state.borrow().render();
}

fn refresh_chips(doc: &web_sys::Document) {
    let list = match doc.get_element_by_id("script-saved-list") {
        Some(el) => el, None => return,
    };
    list.set_inner_html("");
    for name in ls_script_keys() {
        let chip = doc.create_element("span").unwrap();
        chip.set_attribute("class", "script-chip").ok();
        chip.set_text_content(Some(&name));
        list.append_child(&chip).ok();
    }
}

fn setup_scripts(
    doc:          &web_sys::Document,
    hist:         &web_sys::Element,
    slider_panel: &web_sys::Element,
    state:        Rc<RefCell<State>>,
) {
    let area   = doc.get_element_by_id("script-area").expect("#script-area missing")
        .dyn_into::<web_sys::HtmlTextAreaElement>().expect("not a textarea");
    let name_el = doc.get_element_by_id("script-name").expect("#script-name missing")
        .dyn_into::<web_sys::HtmlInputElement>().expect("not an input");
    let file_input = doc.get_element_by_id("file-input").expect("#file-input missing")
        .dyn_into::<web_sys::HtmlInputElement>().expect("not an input");

    refresh_chips(doc);

    // Ctrl+Enter in textarea → run
    {
        let area_c  = area.clone();
        let doc_c   = doc.clone();
        let hist_c  = hist.clone();
        let panel_c = slider_panel.clone();
        let state_c = state.clone();
        let name_c  = name_el.clone();
        let cb = Closure::wrap(Box::new(move |e: web_sys::KeyboardEvent| {
            if e.key() == "Enter" && e.ctrl_key() {
                e.prevent_default();
                let script = area_c.value();
                // save automatically under current name if named
                let n = name_c.value();
                let n = n.trim().to_string();
                if !n.is_empty() {
                    ls_set(&format!("{}{}", STORAGE_PREFIX, n), &script);
                    refresh_chips(&doc_c);
                }
                run_script(&script, &doc_c, &hist_c, &panel_c, state_c.clone());
            }
        }) as Box<dyn FnMut(web_sys::KeyboardEvent)>);
        area.add_event_listener_with_callback("keydown", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }

    // Run button
    {
        let area_c  = area.clone();
        let doc_c   = doc.clone();
        let hist_c  = hist.clone();
        let panel_c = slider_panel.clone();
        let state_c = state.clone();
        let name_c  = name_el.clone();
        let cb = Closure::wrap(Box::new(move |_: web_sys::MouseEvent| {
            let script = area_c.value();
            let n = name_c.value();
            let n = n.trim().to_string();
            if !n.is_empty() {
                ls_set(&format!("{}{}", STORAGE_PREFIX, n), &script);
                refresh_chips(&doc_c);
            }
            run_script(&script, &doc_c, &hist_c, &panel_c, state_c.clone());
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        doc.get_element_by_id("btn-run").unwrap()
            .add_event_listener_with_callback("click", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }

    // Save button → download .se3 file (also persists to localStorage for chips)
    {
        let area_c = area.clone();
        let doc_c  = doc.clone();
        let name_c = name_el.clone();
        let cb = Closure::wrap(Box::new(move |_: web_sys::MouseEvent| {
            let n = name_c.value().trim().to_string();
            let content = area_c.value();
            let filename = if n.is_empty() { "script.se3".to_string() } else { format!("{}.se3", n) };
            if !n.is_empty() {
                ls_set(&format!("{}{}", STORAGE_PREFIX, n), &content);
                refresh_chips(&doc_c);
            }
            download_text(&doc_c, &content, &filename);
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        doc.get_element_by_id("btn-save").unwrap()
            .add_event_listener_with_callback("click", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }

    // Load button → open file picker
    {
        let fi = file_input.clone();
        let cb = Closure::wrap(Box::new(move |_: web_sys::MouseEvent| {
            fi.click();
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        doc.get_element_by_id("btn-load").unwrap()
            .add_event_listener_with_callback("click", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }

    // File input change → read file and populate textarea
    {
        let area_c  = area.clone();
        let name_c  = name_el.clone();
        let cb = Closure::wrap(Box::new(move |e: web_sys::Event| {
            let input = match e.target().and_then(|t| t.dyn_into::<web_sys::HtmlInputElement>().ok()) {
                Some(i) => i,
                None => return,
            };
            let files = match input.files() { Some(f) => f, None => return };
            let file  = match files.get(0)  { Some(f) => f, None => return };
            let file_name = file.name();
            let reader = match web_sys::FileReader::new() { Ok(r) => r, Err(_) => return };
            let reader_c   = reader.clone();
            let area_inner = area_c.clone();
            let name_inner = name_c.clone();
            let onload = Closure::<dyn FnMut()>::new(move || {
                if let Ok(result) = reader_c.result() {
                    if let Some(text) = result.as_string() {
                        area_inner.set_value(&text);
                        let stem = file_name.strip_suffix(".se3").unwrap_or(&file_name);
                        name_inner.set_value(stem);
                    }
                }
            });
            reader.set_onload(Some(onload.as_ref().unchecked_ref()));
            onload.forget();
            reader.read_as_text(&file).ok();
            // Reset so the same file can be loaded again if needed
            input.set_value("");
        }) as Box<dyn FnMut(web_sys::Event)>);
        file_input.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }

    // New button — clears textarea and name
    {
        let area_c = area.clone();
        let name_c = name_el.clone();
        let cb = Closure::wrap(Box::new(move |_: web_sys::MouseEvent| {
            area_c.set_value("");
            name_c.set_value("");
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        doc.get_element_by_id("btn-new").unwrap()
            .add_event_listener_with_callback("click", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }

    // Click on a chip → load that script
    {
        let area_c = area.clone();
        let name_c = name_el.clone();
        let cb = Closure::wrap(Box::new(move |e: web_sys::MouseEvent| {
            let target = match e.target().and_then(|t| t.dyn_into::<web_sys::Element>().ok()) {
                Some(el) if el.class_name() == "script-chip" => el,
                _ => return,
            };
            let n = target.text_content().unwrap_or_default();
            name_c.set_value(&n);
            if let Some(body) = ls_get(&format!("{}{}", STORAGE_PREFIX, n)) {
                area_c.set_value(&body);
            }
        }) as Box<dyn FnMut(web_sys::MouseEvent)>);
        doc.get_element_by_id("script-saved-list").unwrap()
            .add_event_listener_with_callback("click", cb.as_ref().unchecked_ref()).unwrap();
        cb.forget();
    }
}
