//! Load and unload requests: `/api/chat` with no messages and
//! `/api/generate` with no prompt.

use std::sync::Arc;
use std::time::Duration;

use axum::{http::StatusCode, response::IntoResponse, response::Response, Json};

use super::model_name::{is_known, not_found, resolve};
use super::ollama_error::{bad_request, from_openai, ollama_error};
use super::ollama_render::{Kind, Render};
use super::ollama_types::OllamaKeepAlive;
use crate::engine::KeepAlive;
use crate::server::generation::apply_keep_alive;
use crate::server::handlers::{select_executor, AppState};

/// Load the model `requested` names, or unload it when `keep_alive` is
/// zero, once a load of it in flight ends. The reply has empty output and
/// `done_reason` `load` or `unload`.
pub(super) async fn load_reply(
    state: &Arc<AppState>,
    requested: &str,
    keep_alive: Option<&OllamaKeepAlive>,
    kind: Kind,
) -> Response {
    let keep_alive = match keep_alive.map(OllamaKeepAlive::parse).transpose() {
        Ok(keep_alive) => keep_alive,
        Err(e) => return bad_request(&e.to_string()),
    };
    let name = resolve(state, requested).await;
    let render = Render::new(kind);
    if keep_alive == Some(KeepAlive(Some(Duration::ZERO))) {
        if !is_known(state, &name).await {
            return ollama_error(StatusCode::NOT_FOUND, &not_found(requested));
        }
        // A model that still loads has nothing to unload yet. The task runs
        // on when the client leaves during the wait.
        let scheduler = Arc::clone(&state.scheduler);
        let unload = tokio::spawn(async move {
            scheduler.wait_for_load(&name).await;
            scheduler.set_keep_alive(&name, Some(Duration::ZERO)).await;
        });
        if let Err(e) = unload.await {
            return ollama_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string());
        }
        return (StatusCode::OK, Json(render.lifecycle(requested, "unload"))).into_response();
    }
    if let Err(response) = select_executor(state, &name, None).await {
        return from_openai(*response, requested).await;
    }
    apply_keep_alive(state, &name, &keep_alive).await;
    (StatusCode::OK, Json(render.lifecycle(requested, "load"))).into_response()
}

/// End-to-end runs through the router on a loaded seeded model.
#[cfg(all(test, not(any(feature = "cuda", feature = "wgpu"))))]
mod tests {
    use std::sync::{mpsc, Arc};
    use std::time::Duration;

    use anyhow::Result;
    use serde_json::json;

    use super::super::e2e_rig::{Rig, MODEL, REQUESTED};
    use crate::engine::test_support::seeded_full_vocab_executor;

    /// Starts a load of [`MODEL`] that ends once the returned sender drops.
    async fn held_load(rig: &Rig) -> Result<(mpsc::Sender<()>, tokio::task::JoinHandle<bool>)> {
        rig.state.scheduler.unload(MODEL).await;
        let (end, held) = mpsc::channel::<()>();
        let (started, running) = tokio::sync::oneshot::channel();
        let state = Arc::clone(&rig.state);
        let load = tokio::spawn(async move {
            let make = move |_: &std::path::Path| {
                let _ = started.send(());
                let _ = held.recv();
                seeded_full_vocab_executor(1)
            };
            state.scheduler.load_base(MODEL, make).await.is_ok()
        });
        running.await?;
        Ok((end, load))
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unload_during_a_load_unloads_the_model() -> Result<()> {
        let rig = Rig::new().await?;
        let (end, load) = held_load(&rig).await?;
        let body = json!({"model": REQUESTED, "keep_alive": 0});
        let unload = async {
            tokio::time::sleep(Duration::from_millis(50)).await;
            drop(end);
            load.await
        };
        let (got, loaded) = tokio::join!(rig.ok("/api/generate", &body), unload);
        assert!(loaded?, "the load failed");
        assert_eq!(got?["done_reason"], "unload");
        assert!(!rig.state.scheduler.is_loaded(MODEL).await);
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn an_unload_whose_client_leaves_during_a_load_unloads_the_model() -> Result<()> {
        let rig = Rig::new().await?;
        let (end, load) = held_load(&rig).await?;
        let body = json!({"model": REQUESTED, "keep_alive": 0});
        let left =
            tokio::time::timeout(Duration::from_millis(500), rig.post("/api/generate", &body));
        assert!(left.await.is_err(), "the unload did not wait for the load");
        drop(end);
        assert!(load.await?, "the load failed");
        for _ in 0..200 {
            if !rig.state.scheduler.is_loaded(MODEL).await {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the model stayed loaded")
    }

    #[tokio::test]
    async fn an_empty_request_loads_and_keep_alive_zero_unloads() -> Result<()> {
        let rig = Rig::new().await?;
        let load = json!({"model": REQUESTED, "messages": []});
        let got = rig.ok("/api/chat", &load).await?;
        assert_eq!(got["done"], true, "{got}");
        assert_eq!(got["done_reason"], "load", "{got}");
        assert_eq!(got["model"], REQUESTED, "{got}");
        assert_eq!(got["message"]["content"], "", "{got}");
        let got = rig
            .ok("/api/generate", &json!({"model": REQUESTED}))
            .await?;
        assert_eq!(got["done_reason"], "load", "{got}");
        assert_eq!(got["response"], "", "{got}");
        assert!(rig.state.scheduler.is_loaded(MODEL).await);

        let unload = json!({"model": REQUESTED, "messages": [], "keep_alive": 0});
        let got = rig.ok("/api/chat", &unload).await?;
        assert_eq!(got["done"], true, "{got}");
        assert_eq!(got["done_reason"], "unload", "{got}");
        assert!(!rig.state.scheduler.is_loaded(MODEL).await);
        let loaded = rig.state.scheduler.list_loaded().await;
        assert!(loaded.iter().all(|m| m.name != MODEL));
        Ok(())
    }
}
