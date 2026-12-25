//! Keeps web pages away from a server that only this computer should reach.
//!
//! A page can point its own domain at a loopback address, and the browser then
//! treats the server as part of that page's site. The request still names the
//! page's domain in `Host`, which no local client does.

use std::net::{IpAddr, SocketAddr};

use axum::Router;
use axum::extract::Request;
use axum::http::StatusCode;
use axum::http::header::HOST;
use axum::http::uri::Authority;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};

use crate::errors::{InferenceError, InferenceErrorKind};

/// Makes `router` refuse requests addressed to a public name when it is served
/// on a loopback address. On any other address the names clients use are not
/// known, so `router` is returned as it is.
pub fn local_names_only(router: Router, bound: SocketAddr) -> Router {
    if !bound.ip().to_canonical().is_loopback() {
        return router;
    }
    router.layer(middleware::from_fn(refuse_public_names))
}

async fn refuse_public_names(request: Request, next: Next) -> Response {
    let mut names = request
        .headers()
        .get_all(HOST)
        .iter()
        .map(|host| host.to_str().unwrap_or_default())
        .chain(request.uri().authority().map(Authority::as_str));
    // Browsers always send a name, so a request without one is let through.
    if names.all(is_local_name) {
        return next.run(request).await;
    }
    InferenceError::from_kind(
        StatusCode::FORBIDDEN,
        InferenceErrorKind::InvalidRequest,
        "this server answers only to localhost, an IP address or a .internal name; \
         a proxy in front of it must set the Host header to one of these",
    )
    .into_response()
}

/// Whether no public DNS record can make `host` lead here: an IP address,
/// `localhost`, or a name in a domain reserved for private use.
fn is_local_name(host: &str) -> bool {
    let Ok(authority) = host.parse::<Authority>() else {
        return false;
    };
    if authority.as_str().contains('@') {
        return false;
    }
    let name = authority.host();
    let address = name
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(name);
    if address.parse::<IpAddr>().is_ok() {
        return true;
    }
    let name = name.strip_suffix('.').unwrap_or(name).to_ascii_lowercase();
    name == "localhost" || name.ends_with(".localhost") || name.ends_with(".internal")
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::routing::get;
    use tower::ServiceExt;

    async fn status(bound: &str, uri: &str, hosts: &[&str]) -> StatusCode {
        let router = Router::new().route("/", get(|| async { "ok" }));
        let mut request = Request::builder().uri(uri);
        for host in hosts {
            request = request.header(HOST, *host);
        }
        local_names_only(router, bound.parse().unwrap())
            .oneshot(request.body(Body::empty()).unwrap())
            .await
            .unwrap()
            .status()
    }

    #[tokio::test]
    async fn a_loopback_server_answers_only_to_local_names() {
        for host in [
            "127.0.0.1:9337",
            "127.0.0.1",
            "[::1]:9337",
            "192.168.1.5:9337",
            "localhost:9337",
            "LOCALHOST",
            "localhost.:9337",
            "app.localhost:9337",
            "host.docker.internal:9337",
        ] {
            assert_eq!(status("127.0.0.1:9337", "/", &[host]).await, 200, "{host}");
        }
        for host in [
            "evil.example:9337",
            "evil.example",
            "localhost.evil.example:9337",
            "127.0.0.1.evil.example",
            "notlocalhost:9337",
            "internal",
            "127.0.0.1@evil.example",
            "evil.example@127.0.0.1",
            "",
        ] {
            assert_eq!(status("127.0.0.1:9337", "/", &[host]).await, 403, "{host}");
        }
    }

    #[tokio::test]
    async fn every_name_in_a_request_counts() {
        let bound = "[::1]:9337";
        assert_eq!(status(bound, "/", &[]).await, 200);
        let mixed = ["localhost", "evil.example"];
        assert_eq!(status(bound, "/", &mixed).await, 403);
        assert_eq!(status(bound, "http://evil.example/", &[]).await, 403);
        assert_eq!(status(bound, "/missing", &["evil.example"]).await, 403);
    }

    #[tokio::test]
    async fn a_server_on_another_address_accepts_any_name() {
        for bound in ["0.0.0.0:9337", "192.168.1.5:9337", "[::]:9337"] {
            assert_eq!(status(bound, "/", &["models.example"]).await, 200);
        }
        assert_eq!(
            status("[::ffff:127.0.0.1]:1", "/", &["models.example"]).await,
            403
        );
    }
}
