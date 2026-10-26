//! Zethus Studio in its own window.
//!
//! The window shows the same studio as the browser does. It adds two things a browser tab cannot do:
//!
//! * it finds the local engine, or starts it, before showing anything, and
//! * when it was the one that started the engine, it stops it again on close (the GPU is free the moment the
//!   window is gone). An engine that was already running is left alone.
//!
//! The studio itself is not inside this exe: the engine serves the built page (`frontend/dist`) on its own
//! port, so the window is same-origin with the API and rebuilding the studio never means rebuilding the exe.
//! In a development build (`cargo run`) the window opens the dev server instead, exactly like a browser tab.
//!
//! Optional: the browser workflow (`npm run dev`) does not know this folder exists.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod engine;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

use tauri::{AppHandle, Manager, RunEvent, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};

const WINDOW: &str = "main";
const TITLE: &str = "Zethus Studio";

/// The line the start page shows. A thread repeats it until the window moves on, so a line sent before the
/// page had finished loading still arrives.
#[derive(Default)]
struct Splash {
    text: String,
    detail: String,
    failed: bool,
    done: bool,
}

struct Shell {
    plan: engine::Plan,
    /// Set as soon as this window begins starting the engine itself. An engine that was already running when
    /// the window opened is never stopped by it.
    started_engine: AtomicBool,
    /// A close dialog is open (a second click on the close button must not stack another).
    asking: AtomicBool,
    splash: Mutex<Splash>,
}

impl Shell {
    fn new(plan: engine::Plan) -> Shell {
        Shell { plan, started_engine: AtomicBool::new(false), asking: AtomicBool::new(false), splash: Mutex::new(Splash::default()) }
    }

    fn splash(&self) -> MutexGuard<'_, Splash> {
        self.splash.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn say(&self, text: &str) {
        self.splash().text = text.to_string();
    }

    fn fail(&self, title: &str, detail: &str) {
        let mut splash = self.splash();
        splash.text = title.to_string();
        splash.detail = detail.to_string();
        splash.failed = true;
    }

    fn finish(&self) {
        self.splash().done = true;
    }

    fn owns_engine(&self) -> bool {
        should_stop(self.started_engine.load(Ordering::SeqCst), self.plan.keep_engine)
    }
}

/// Closing the window stops the engine only when this window started it and was not told to leave it running.
fn should_stop(started_here: bool, keep_engine: bool) -> bool {
    started_here && !keep_engine
}

/// The script that puts the current line on the start page.
fn splash_script(splash: &Splash) -> String {
    let text = serde_json::to_string(&splash.text).unwrap_or_else(|_| "\"\"".to_string());
    if splash.failed {
        let detail = serde_json::to_string(&splash.detail).unwrap_or_else(|_| "\"\"".to_string());
        format!("window.zethusFail&&window.zethusFail({text},{detail})")
    } else {
        format!("window.zethusStatus&&window.zethusStatus({text})")
    }
}

fn main() {
    tauri::Builder::default()
        // a second launch brings the first window forward instead of racing it to start another engine
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(window) = app.get_webview_window(WINDOW) {
                let _ = window.unminimize();
                let _ = window.show();
                let _ = window.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let plan = engine::Plan::from_env();
            let window = open_window(app.handle(), &plan)?;
            app.manage(Shell::new(plan));
            if !tauri::is_dev() {
                // release build: the window opened the start page; find or start the engine, then move on
                announce(app.handle().clone());
                let handle = app.handle().clone();
                thread::spawn(move || bootstrap(&handle, &window));
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                confirm_close(window.app_handle(), api);
            }
        })
        .build(tauri::generate_context!())
        .expect("the window could not be created")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                if let Some(shell) = app.try_state::<Shell>() {
                    if shell.owns_engine() {
                        engine::stop(&shell.plan);
                    }
                }
            }
        });
}

fn open_window(app: &AppHandle, plan: &engine::Plan) -> tauri::Result<WebviewWindow> {
    let profile = plan.profile_dir();
    let _ = std::fs::create_dir_all(&profile);
    WebviewWindowBuilder::new(app, WINDOW, WebviewUrl::App("index.html".into()))
        .title(TITLE)
        .inner_size(1440.0, 900.0)
        .min_inner_size(360.0, 480.0)
        .center()
        .background_color(tauri::window::Color(10, 11, 14, 255))
        // the studio takes photos dropped on the stage; the default handler would swallow those drops
        .disable_drag_drop_handler()
        .data_directory(profile)
        .build()
}

/// Repeat the current start-page line until the window has moved on to the studio.
fn announce(app: AppHandle) {
    thread::spawn(move || loop {
        let Some(shell) = app.try_state::<Shell>() else {
            thread::sleep(Duration::from_millis(100));
            continue;
        };
        let (script, done) = {
            let splash = shell.splash();
            (splash_script(&splash), splash.done)
        };
        if done {
            break;
        }
        if let Some(window) = app.get_webview_window(WINDOW) {
            let _ = window.eval(&script);
        }
        thread::sleep(Duration::from_millis(500));
    });
}

/// Find the engine or start it, then open the studio page in the window.
fn bootstrap(app: &AppHandle, window: &WebviewWindow) {
    let shell = app.state::<Shell>();
    let plan = shell.plan.clone();

    shell.say("Looking for the engine");
    if engine::health(&plan).is_some() {
        shell.say("Engine found. Opening the studio");
    } else {
        shell.started_engine.store(true, Ordering::SeqCst);
        shell.say("Starting the engine. The models load first, which takes about a minute");
        if let Err(failed) = engine::start(&plan) {
            if failed.already_running {
                // somebody else's engine that is still loading: not this window's to stop
                shell.started_engine.store(false, Ordering::SeqCst);
                shell.say("An engine is already starting. Waiting for it");
            }
            let wait = if failed.already_running { engine::START_WAIT_SECONDS } else { 15 };
            if engine::wait_for_health(&plan, Duration::from_secs(wait)).is_none() {
                shell.fail(&failed.summary, &failed.detail);
                return;
            }
        }
        shell.say("Engine ready. Opening the studio");
    }

    let url = if engine::serves_studio("127.0.0.1", plan.engine_port) {
        plan.engine_url()
    } else if engine::serves_studio("localhost", plan.dev_port) {
        // an engine that was started by hand, without the studio page: the dev server shows the same studio
        plan.dev_url()
    } else {
        let started_here = shell.started_engine.load(Ordering::SeqCst);
        shell.fail(
            "There is no studio page to show",
            &if started_here {
                format!("The engine is running, but the studio has not been built.\nRun `npm run build` in {}\\frontend and open this app again.", plan.root.display())
            } else {
                format!(
                    "An engine is already running, but it was started without the studio page and the dev server is not running.\nStop it with {} and open this app again: the app then starts the engine itself.",
                    plan.stop_script().display()
                )
            },
        );
        return;
    };

    shell.finish();
    match url.parse::<tauri::Url>() {
        Ok(address) => {
            let _ = window.navigate(address);
        }
        Err(error) => shell.fail("The studio address is not valid", &format!("{url}: {error}")),
    }
}

/// Closing while a generation runs on an engine this window started would throw the work away: ask first.
fn confirm_close(app: &AppHandle, api: &tauri::CloseRequestApi) {
    let Some(shell) = app.try_state::<Shell>() else { return };
    if !shell.owns_engine() {
        return;
    }
    if !engine::health(&shell.plan).map_or(false, |h| h.busy) {
        return;
    }
    api.prevent_close();
    if shell.asking.swap(true, Ordering::SeqCst) {
        return;
    }
    let app = app.clone();
    thread::spawn(move || {
        let leave = app
            .dialog()
            .message("A generation is still running. Closing now cancels it and stops the engine.")
            .title(TITLE)
            .kind(MessageDialogKind::Warning)
            .buttons(MessageDialogButtons::OkCancelCustom("Close anyway".to_string(), "Keep working".to_string()))
            .blocking_show();
        if let Some(shell) = app.try_state::<Shell>() {
            shell.asking.store(false, Ordering::SeqCst);
        }
        if leave {
            app.exit(0);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_engine_this_window_started_is_stopped() {
        assert!(should_stop(true, false));
        assert!(!should_stop(false, false));
        assert!(!should_stop(true, true));
        assert!(!should_stop(false, true));
    }

    #[test]
    fn start_page_script_escapes_what_it_shows() {
        let progress = Splash { text: "Starting \"the\" engine\nnow".into(), ..Splash::default() };
        assert_eq!(
            splash_script(&progress),
            "window.zethusStatus&&window.zethusStatus(\"Starting \\\"the\\\" engine\\nnow\")"
        );
        let failure = Splash { text: "No".into(), detail: "C:\\a\\b</script>".into(), failed: true, done: false };
        let script = splash_script(&failure);
        assert!(script.starts_with("window.zethusFail&&window.zethusFail(\"No\","));
        assert!(script.contains("C:\\\\a\\\\b</script>"), "{script}");
    }
}
