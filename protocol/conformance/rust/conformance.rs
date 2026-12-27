#[allow(dead_code)]
mod types {
    include!("../../generated/types.rs");
}

use types::*;

fn main() {
    let hello = HelloParams {
        client: ClientInfo {
            name: "SoraDesk".into(),
            product: "soradesk".into(),
            version: "0.3.0".into(),
            platform: Some("macos".into()),
        },
        protocol: ProtocolRange { min: 2, max: 2 },
        capabilities: Some(vec!["core.hello".into(), "core.ping".into()]),
        auth: Some(AuthRequest { token: None }),
    };
    let _ = hello;

    let ping_params = PingParams {
        ts: Some(1_760_000_000_000),
    };
    let _ = ping_params;
    let _ = PingResult {
        ts: 1_760_000_000_000,
        server_time: 1_760_000_000_123,
    };

    let _ = CancelParams {
        request_id: Some("r-42".into()),
        turn_id: None,
    };
    let _ = CancelResult { cancelled: true };

    let _ = ResumeParams {
        session_id: "s-1".into(),
        last_seq: Some(4),
    };
    let _ = ResumeResult {
        replayed: 2,
        last_seq: 6,
        truncated: false,
    };

    let _ = UpdateParams {};
    let _ = UpdateResult {
        started: true,
        restart: true,
    };

    let mut event = JsonMap::new();
    event.insert("device_token".into(), Json::String("dev-token".into()));
    let _ = EventFrame {
        v: 2,
        r#type: "core.pairing.approved".into(),
        event,
        seq: Some(1),
        topic: None,
        event_seq: None,
    };

    let _ = HelloResult {
        server: ServerInfo {
            name: "SoraAgent".into(),
            version: "0.4.1".into(),
            adapter: None,
            adapter_version: None,
        },
        protocol: 2,
        namespaces: vec!["core".into()],
        capabilities: vec!["core.hello".into()],
        limits: Limits {
            max_frame_bytes: 1_048_576,
            max_upload_bytes: 26_214_400,
            max_fetch_bytes: None,
            max_inflight: 8,
            replay_window: Some(256),
            hello_timeout_ms: Some(10_000),
            max_outbox: Some(1024),
        },
        auth: AuthInfo {
            paired: true,
            scopes: vec!["chat".into()],
            expires_at: None,
            pairing: None,
            reason: None,
        },
        resume: ResumeInfo {
            supported: true,
            replay_window: 256,
        },
    };

    let _ = SuccessFrame {
        v: 2,
        id: Json::String("h-1".into()),
        ok: true,
        result: None,
    };
    let _ = ErrorFrame {
        v: 2,
        id: Json::String("x-1".into()),
        ok: false,
        error: ErrorInfo {
            code: "core.unauthorized".into(),
            message: "no".into(),
            retryable: Some(false),
            details: None,
        },
    };

    println!("rust conformance ok");
}
