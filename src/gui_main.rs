mod agent;
mod config;
mod gguf_meta;
mod llm;
mod metrics;
mod protocol;
mod server;
mod tools;

use crate::agent::{ChatMessage, format_chatml};
use crate::config::{AppConfig, detect_gpu, plan_vram};
use crate::gguf_meta::{ModelEntry, scan_models_async};
use crate::llm::{EngineConfig, LlmHandle, SpecMode};
use crate::metrics::GenStats;
use eframe::egui;
use std::sync::mpsc;

struct MiniLlmApp {
    rt: tokio::runtime::Runtime,
    llm: LlmHandle,
    cfg: AppConfig,
    models: Vec<ModelEntry>,
    scan_rx: Option<mpsc::Receiver<Vec<ModelEntry>>>,
    scanning: bool,
    status: String,

    messages: Vec<ChatMessage>,
    input: String,
    generating: bool,
    stream_rx: Option<mpsc::Receiver<String>>,
    done_rx: Option<mpsc::Receiver<Result<GenStats, String>>>,
    last_stats: Option<GenStats>,
    spec_enabled: bool,
}

impl MiniLlmApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio runtime");
        let cfg = AppConfig::load();
        let llm = LlmHandle::spawn_unloaded();
        let scan_rx = Some(scan_models_async(cfg.effective_model_dirs()));

        Self {
            rt,
            llm,
            cfg,
            models: Vec::new(),
            scan_rx,
            scanning: true,
            status: "Scanning for local .gguf models...".to_string(),
            messages: vec![ChatMessage {
                role: "system",
                content: "You are a concise, accurate software engineering assistant.".into(),
            }],
            input: String::new(),
            generating: false,
            stream_rx: None,
            done_rx: None,
            last_stats: None,
            spec_enabled: true,
        }
    }

    fn trigger_rescan(&mut self) {
        if !self.scanning {
            self.scan_rx = Some(scan_models_async(self.cfg.effective_model_dirs()));
            self.scanning = true;
            self.status = "Rescanning model directories...".to_string();
        }
    }

    fn load_model(&mut self, entry: &ModelEntry) {
        let gpu = detect_gpu();
        let plan = match plan_vram(&entry.path, gpu.as_ref()) {
            Ok(p) => p,
            Err(e) => {
                self.status = format!("VRAM plan error: {e}");
                return;
            }
        };
        let eng = EngineConfig {
            model_path: entry.path.clone(),
            n_ctx: plan.recommended_ctx,
            n_batch: plan.recommended_batch,
            use_q8_kv: plan.use_q8_kv,
            temperature: self.cfg.temperature,
        };
        let llm = self.llm.clone();
        match self.rt.block_on(llm.load_model(eng)) {
            Ok(info) => {
                self.messages.truncate(1);
                self.status = format!(
                    "Loaded {} (n_ctx={}, Q8_KV={})",
                    info.model_name, info.n_ctx, info.use_q8_kv
                );
            }
            Err(e) => {
                self.status = format!("Load failed: {e}");
            }
        }
    }

    fn send_prompt(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() || self.generating {
            return;
        }
        self.input.clear();
        self.messages.push(ChatMessage {
            role: "user",
            content: text,
        });
        let prompt = format_chatml(&self.messages);
        self.messages.push(ChatMessage {
            role: "assistant",
            content: String::new(),
        });

        let llm = self.llm.clone();
        let (tok_tx, tok_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        self.stream_rx = Some(tok_rx);
        self.done_rx = Some(done_rx);
        self.generating = true;

        self.rt.spawn(async move {
            match llm.generate(prompt, 768, None).await {
                Ok((mut rx, finish)) => {
                    while let Some(chunk) = rx.recv().await {
                        let _ = tok_tx.send(chunk);
                    }
                    let res = match finish.await {
                        Ok(Ok(s)) => Ok(s),
                        Ok(Err(e)) => Err(e.to_string()),
                        Err(e) => Err(e.to_string()),
                    };
                    let _ = done_tx.send(res);
                }
                Err(e) => {
                    let _ = done_tx.send(Err(e.to_string()));
                }
            }
        });
    }
}

impl eframe::App for MiniLlmApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Poll background GGUF scan
        if let Some(rx) = &self.scan_rx
            && let Ok(models) = rx.try_recv()
        {
            self.status = format!("Found {} model(s).", models.len());
            self.models = models;
            self.scanning = false;
            self.scan_rx = None;
        }

        // Poll streaming tokens
        if let Some(rx) = &self.stream_rx {
            let mut got = false;
            while let Ok(chunk) = rx.try_recv() {
                if let Some(last) = self.messages.last_mut() {
                    last.content.push_str(&chunk);
                }
                got = true;
            }
            if got {
                ctx.request_repaint();
            }
        }

        // Poll completion
        if let Some(rx) = &self.done_rx
            && let Ok(res) = rx.try_recv()
        {
            self.generating = false;
            self.stream_rx = None;
            self.done_rx = None;
            match res {
                Ok(stats) => {
                    self.status = stats.summary_line();
                    self.last_stats = Some(stats);
                }
                Err(e) => {
                    self.status = format!("Error: {e}");
                }
            }
        }

        // Left sidebar: model selector & controls
        egui::SidePanel::left("models_panel")
            .resizable(true)
            .default_width(290.0)
            .show(ctx, |ui| {
                ui.heading("mini-llm");
                ui.label(format!("Active: {}", self.llm.model_name()));
                ui.separator();

                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(!self.scanning, egui::Button::new("Rescan .gguf"))
                        .clicked()
                    {
                        self.trigger_rescan();
                    }
                    if ui.button("Unload").clicked() {
                        let _ = self.rt.block_on(self.llm.unload_model());
                        self.status = "Model unloaded (VRAM freed).".to_string();
                    }
                });

                ui.horizontal(|ui| {
                    if ui.button("Clear KV").clicked() {
                        let _ = self.rt.block_on(self.llm.clear_cache());
                        self.messages.truncate(1);
                        self.status = "KV cache cleared.".to_string();
                    }
                    if ui.checkbox(&mut self.spec_enabled, "N-gram Spec").changed() {
                        let mode = if self.spec_enabled {
                            SpecMode::default()
                        } else {
                            SpecMode::Off
                        };
                        let _ = self.rt.block_on(self.llm.set_spec_mode(mode));
                    }
                });

                ui.separator();
                ui.label(egui::RichText::new("Discovered Models").strong());

                egui::ScrollArea::vertical().show(ui, |ui| {
                    let snapshot = self.models.clone();
                    for entry in &snapshot {
                        let arch = entry.architecture.as_deref().unwrap_or("?");
                        let quant = entry.quant.as_deref().unwrap_or("?");
                        let fit = if entry.fits_6gb_vram {
                            "6GB OK"
                        } else {
                            "Tight"
                        };
                        let label = format!(
                            "{}\n{:.2} GiB • {} • {} • {}",
                            entry.id,
                            entry.size_gib(),
                            arch,
                            quant,
                            fit
                        );
                        if ui.button(label).clicked() && !self.generating {
                            self.load_model(entry);
                        }
                    }
                });
            });

        // Bottom status bar
        egui::TopBottomPanel::bottom("status_bar").show(ctx, |ui| {
            ui.label(&self.status);
        });

        // Main chat panel
        egui::CentralPanel::default().show(ctx, |ui| {
            let avail_h = ui.available_height() - 68.0;
            egui::ScrollArea::vertical()
                .max_height(avail_h.max(120.0))
                .stick_to_bottom(true)
                .show(ui, |ui| {
                    for m in self.messages.iter().skip(1) {
                        let role_tag = if m.role == "user" { "You" } else { "Assistant" };
                        ui.label(egui::RichText::new(role_tag).strong());
                        ui.label(&m.content);
                        ui.add_space(6.0);
                    }
                });

            ui.separator();
            ui.horizontal(|ui| {
                let edit = ui.add(
                    egui::TextEdit::singleline(&mut self.input)
                        .desired_width(ui.available_width() - 90.0)
                        .hint_text("Ask anything... (Enter to send)"),
                );
                let enter_pressed =
                    edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                if (ui
                    .button(if self.generating { "Stop" } else { "Send" })
                    .clicked()
                    || enter_pressed)
                {
                    if self.generating {
                        self.llm.cancel();
                    } else {
                        self.send_prompt();
                    }
                }
            });
        });

        if self.scanning || self.generating {
            ctx.request_repaint();
        }
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("mini-llm")
            .with_inner_size([1100.0, 720.0]),
        ..Default::default()
    };
    eframe::run_native(
        "mini-llm",
        options,
        Box::new(|cc| Ok(Box::new(MiniLlmApp::new(cc)))),
    )
}
