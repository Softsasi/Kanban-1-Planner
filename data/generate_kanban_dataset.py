"""Build a curated, schema-strict Softsasi AI Kanban Generator training & eval dataset.

Grounded in:
- C:\\Users\\softs\\Documents\\Softsasi-Legacy\\forms\\account.html
  - exportAllTasks(), previewImportData(), importTasks(), renderTaskCard(),
    renderTaskListView(), migrateChecklistData(), addNewColumn(), hexToRGBA()
- C:\\Users\\softs\\Documents\\Softsasi-Legacy\\assets\\php\\kanban_mailer.php
  - ai_generate (Generate New JSON + Modify JSON below)
- Structural patterns observed across Softsasi Firebase Kanban exports
  (strictly zero PII: synthetic/anonymized org & task details only).

Outputs standard ChatML JSONL compatible with Unsloth Studio (`messages` field):
- c:\\Users\\softs\\Documents\\Unsloth\\softsasi_kanban_train.jsonl (1,000 rows)
- c:\\Users\\softs\\Documents\\Unsloth\\softsasi_kanban_eval.jsonl  (80 rows)
"""

from __future__ import annotations

import copy
import json
import random
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SEED = 20261130
RNG = random.Random(SEED)

OUT_DIR = Path(r"c:\Users\softs\Documents\Unsloth")
TRAIN_PATH = OUT_DIR / "softsasi_kanban_train.jsonl"
EVAL_PATH = OUT_DIR / "softsasi_kanban_eval.jsonl"

TARGET_TRAIN = 1000
TARGET_EVAL = 80
MAX_ROW_CHARS = 12000  # Keeps every example comfortably under max_seq_length=4096

# Exact hex palette from addNewColumn() / defaultColumns in account.html
HEX_PALETTE: dict[str, str] = {
    "gray": "#6b7280",
    "blue": "#3b82f6",
    "green": "#10b981",
    "orange": "#f97316",
    "purple": "#a855f7",
    "red": "#ef4444",
    "yellow": "#eab308",
    "cyan": "#06b6d4",
    "pink": "#ec4899",
}
HEX_VALUES = list(HEX_PALETTE.values())

# Exact label pills in #vt-labels-row in account.html
# Priority mapping: red -> high, orange/yellow -> medium, green -> low
VALID_LABELS = {"red", "orange", "yellow", "green", "blue", "purple"}

SYSTEM_PROMPT = (
    "You are Softsasi Kanban AI, a precision project-planning and JSON engine for "
    "Softsasi Workspace boards. Output ONLY raw valid JSON (no markdown fences, no prose) "
    "matching the Softsasi Kanban Export v1 schema:\n"
    "- Top-level keys: `_softsasi_kanban_export`: true, `version`: 1, `exportedAt` (ISO 8601 UTC), "
    "`boardName` (string), `columns` (array), `tasks` (array).\n"
    "- Each column in `columns`: `{ \"id\": slug-no-spaces, \"name\": string, \"color\": \"#rrggbb\" }` "
    "using valid 6-digit hex colors (e.g. `#6b7280`, `#3b82f6`, `#10b981`, `#eab308`, `#a855f7`, `#ef4444`, `#f97316`, `#06b6d4`, `#ec4899`).\n"
    "- Each task in `tasks`: `title`, `description` (plain text with \\n, NO HTML tags), "
    "`status` (must strictly match an existing `columns[i].id`), `labels` (array from "
    "`[\"red\",\"orange\",\"yellow\",\"green\",\"blue\",\"purple\"]` where `red`=high priority, "
    "`orange`/`yellow`=medium priority, `green`=low priority, `blue`/`purple`=category tags), "
    "`completed` (boolean), `order` (integer spacing e.g. 1000, 2000), optional `dueDate` (ISO 8601 string or omitted), "
    "and `checklists` in grouped format: `[{\"name\": string, \"assignedMembers\": [], \"items\": [{\"text\": string, \"isCompleted\": boolean, \"assignedMembers\": []}]}]`.\n"
    "When modifying an existing board JSON, preserve all unaffected columns, tasks, due dates, labels, and checklists cleanly."
)

# Train orgs vs held-out eval orgs so eval measures real prompt/entity generalization
TRAIN_CLIENTS = [
    "Softsasi Core Platform",
    "NorthStar Retail Ops",
    "Dhaka Cloud Systems",
    "Padma Logistics Hub",
    "Bengal SaaS Suite",
    "Apex Digital Studio",
    "Delta FinTech Portal",
    "Crescent MedTech",
    "Emerald Agro Supply",
    "Metro Commerce Group",
    "Nova EdTech Cloud",
    "Orbit Workspace",
]

EVAL_CLIENTS = [
    "Veridian Enterprise",
    "Solstice Labs",
    "Pioneer Freight Tech",
    "Citadel Security Ops",
]

TRAIN_BLUEPRINTS: list[dict[str, Any]] = [
    {
        "domain": "web_dev",
        "topics": [
            "a full-stack web engineering sprint",
            "upgrading a Laravel + React SaaS admin portal",
            "building multi-tenant RBAC and REST API endpoints",
            "resolving mobile responsiveness and auth security bugs",
            "shipping an enterprise client dashboard release",
        ],
        "columns_variants": [
            [
                {"id": "todo", "name": "To Do", "color": "#6b7280"},
                {"id": "doing", "name": "In Progress", "color": "#3b82f6"},
                {"id": "review", "name": "Code Review", "color": "#eab308"},
                {"id": "done", "name": "Done", "color": "#10b981"},
            ],
            [
                {"id": "backlog", "name": "Backlog", "color": "#a855f7"},
                {"id": "todo", "name": "Sprint To Do", "color": "#6b7280"},
                {"id": "doing", "name": "Doing", "color": "#3b82f6"},
                {"id": "qa", "name": "QA Verification", "color": "#f97316"},
                {"id": "done", "name": "Deployed", "color": "#10b981"},
            ],
        ],
        "tasks": [
            (
                "Harden JWT & Firebase Bearer Auth Middleware",
                "Validate token issuer, audience, and expiration across API routes.\nEnforce strict CORS origin checks and per-IP rate limiting.",
                "red",
                ["blue"],
                [
                    ("Backend Security", ["Verify JWT issuer and audience claims", "Add per-IP rate limiting middleware", "Remove fallback secrets from .env"]),
                    ("QA & Regression", ["Test expired and malformed tokens", "Confirm 401 response payload matches frontend"]),
                ],
            ),
            (
                "Fix Responsive Breakpoints on Dashboard & Kanban",
                "Resolve horizontal overflow on 375px mobile viewports.\nAlign action buttons and modal scroll containers cleanly.",
                "orange",
                ["purple"],
                [
                    ("CSS & Layout", ["Audit flex/grid breakpoints below 768px", "Fix modal max-height and vertical scroll", "Verify touch drag-and-drop handles"]),
                ],
            ),
            (
                "Implement Role-Based Access Control (RBAC) Matrix",
                "Support Owner, Admin, Editor, and Viewer permissions per workspace.\nSync role checks across Firestore rules and backend endpoints.",
                "red",
                ["blue"],
                [
                    ("Permissions Layer", ["Define role capability matrix", "Guard workspace delete and invite routes", "Write role boundary integration tests"]),
                ],
            ),
            (
                "Optimize Slow Queries & Composite Indexes",
                "Eliminate N+1 queries on board load and task comment streams.\nAdd composite indexes for status + order sorting.",
                "yellow",
                ["blue"],
                [
                    ("Performance Tuning", ["Profile slow task fetch queries", "Add composite index definitions", "Benchmark p95 load latency under 180ms"]),
                ],
            ),
            (
                "Build JSON Export & Import Schema Validator",
                "Validate uploaded JSON structure, hex column colors, and grouped checklists.\nDisplay task preview counts before committing batch writes.",
                "orange",
                ["purple"],
                [
                    ("Frontend Validation", ["Check required schema keys and status slugs", "Migrate legacy flat checklists automatically"]),
                    ("Batch Importer", ["Chunk Firestore writes in batches of 10", "Show toast summary on completion"]),
                ],
            ),
            (
                "Automate Staging CI/CD Pipeline & Health Probes",
                "Run lint, unit tests, and smoke checks before merging to main.\nAlert engineering channel on failed health checks.",
                "green",
                ["blue"],
                [
                    ("Pipeline Setup", ["Add test and schema lint workflow", "Configure zero-downtime staging deploy"]),
                ],
            ),
        ],
    },
    {
        "domain": "ai_ml",
        "topics": [
            "an Unsloth LLM fine-tuning and evaluation pipeline",
            "curating ChatML JSONL datasets, training QLoRA, and exporting GGUF",
            "building a structured JSON output model release",
            "shipping an enterprise AI inference model to Hugging Face",
            "running failure analysis and v2 fine-tuning iteration",
        ],
        "columns_variants": [
            [
                {"id": "data-prep", "name": "Data Prep", "color": "#6b7280"},
                {"id": "training", "name": "Training", "color": "#3b82f6"},
                {"id": "eval", "name": "Eval & Benchmark", "color": "#eab308"},
                {"id": "released", "name": "Released", "color": "#10b981"},
            ],
            [
                {"id": "todo", "name": "To Do", "color": "#6b7280"},
                {"id": "doing", "name": "Doing", "color": "#3b82f6"},
                {"id": "review", "name": "Model Review", "color": "#a855f7"},
                {"id": "done", "name": "Done", "color": "#10b981"},
            ],
        ],
        "tasks": [
            (
                "Curate & Sanitize ChatML JSONL Training Split",
                "Build balanced train/eval splits with strict schema assertions.\nStrip all PII, tokens, and malformed examples prior to upload.",
                "red",
                ["purple"],
                [
                    ("Dataset Hygiene", ["Deduplicate prompts across train and eval", "Verify 100% valid JSON assistant outputs", "Confirm token lengths fit max_seq_length=4096"]),
                ],
            ),
            (
                "Run 4-Bit QLoRA Fine-Tuning via Unsloth FSDP2",
                "Train adapter across dual GPUs with gradient checkpointing enabled.\nLog training and validation loss every 20 steps.",
                "red",
                ["blue"],
                [
                    ("Training Run", ["Verify VRAM headroom per GPU", "Enable assistant completions loss masking", "Archive best validation checkpoint"]),
                ],
            ),
            (
                "Benchmark JSON Schema Compliance on Eval Split",
                "Measure first-pass JSON validity, hex-color compliance, and key preservation.\nCompare baseline vs fine-tuned LoRA accuracy.",
                "orange",
                ["blue"],
                [
                    ("Evaluation Suite", ["Verify 100% JSON.parse pass rate", "Check Modify-mode preservation recall", "Verify zero HTML tags in descriptions"]),
                ],
            ),
            (
                "Quantize GGUF & Validate Constrained Decoding",
                "Export merged model to UD-IQ4_XS and Q4_K_M GGUF builds.\nTest OpenAI-compatible json_schema output latency.",
                "yellow",
                ["purple"],
                [
                    ("GGUF Packaging", ["Quantize and check perplexity drift", "Benchmark tokens/sec under llama.cpp"]),
                ],
            ),
            (
                "Publish Hub Repository & Login-Gated Demo Space",
                "Push weights, dataset cards, and Python/API snippets.\nConfigure rate limits and GPU timeout protection.",
                "green",
                ["blue"],
                [
                    ("Release Tasks", ["Write model card benchmark table", "Verify cold-start recovery on ZeroGPU"]),
                ],
            ),
        ],
    },
    {
        "domain": "erp_saas",
        "topics": [
            "an ERP software implementation and rollout",
            "migrating accounting, inventory, and POS modules",
            "building a multi-branch ERP analytics and invoicing system",
            "onboarding an enterprise client onto Softsasi ERP",
        ],
        "columns_variants": [
            [
                {"id": "todo", "name": "To Do", "color": "#6b7280"},
                {"id": "doing", "name": "In Progress", "color": "#3b82f6"},
                {"id": "uat", "name": "Client UAT", "color": "#f97316"},
                {"id": "done", "name": "Live", "color": "#10b981"},
            ],
        ],
        "tasks": [
            (
                "Audit ERP Database Schema & Prisma Migrations",
                "Review general ledger, stock batches, and tenant foreign keys.\nVerify double-entry debit/credit balance constraints.",
                "red",
                ["blue"],
                [
                    ("Schema Verification", ["Audit chart_of_accounts and journal_entries", "Confirm multi-tenant company_id isolation", "Test rollback script on staging snapshot"]),
                ],
            ),
            (
                "Automate Invoice PDF & VAT Breakdown Engine",
                "Support tax tiers, partial milestone payments, and credit notes.\nUse integer minor units for monetary calculations.",
                "orange",
                ["purple"],
                [
                    ("Billing Output", ["Implement itemized VAT calculation", "Verify bilingual invoice alignment"]),
                ],
            ),
            (
                "Configure Low-Stock Alerts & Warehouse Transfers",
                "Track reorder points per branch and inter-warehouse stock moves.\nTrigger instant manager notifications on stockout thresholds.",
                "yellow",
                ["blue"],
                [
                    ("Inventory Controls", ["Add atomic stock decrement lock", "Test concurrent POS checkout updates"]),
                ],
            ),
            (
                "Build Cashflow & AR Aging BI Dashboard",
                "Display 30/60/90-day receivables aging and net cash runway.\nProvide clean CSV and JSON export actions.",
                "orange",
                ["purple"],
                [
                    ("BI Queries", ["Validate gross margin formula", "Add multi-branch date range filter"]),
                ],
            ),
            (
                "Run Staff Onboarding & Monday Cutover Checklist",
                "Train branch cashiers and accountants on daily closing steps.\nReconcile opening trial balance before go-live.",
                "green",
                ["blue"],
                [
                    ("Go-Live Prep", ["Deliver quick-start manual", "Sign off opening balance parity"]),
                ],
            ),
        ],
    },
    {
        "domain": "marketing",
        "topics": [
            "a digital marketing and product launch campaign",
            "a SaaS social media calendar and content pipeline",
            "a B2B lead generation and SEO growth sprint",
            "a conversion funnel redesign with ad creatives",
        ],
        "columns_variants": [
            [
                {"id": "ideas", "name": "Ideas", "color": "#a855f7"},
                {"id": "todo", "name": "To Do", "color": "#6b7280"},
                {"id": "producing", "name": "Producing", "color": "#3b82f6"},
                {"id": "scheduled", "name": "Scheduled", "color": "#eab308"},
                {"id": "published", "name": "Published", "color": "#10b981"},
            ],
            [
                {"id": "todo", "name": "To Do", "color": "#6b7280"},
                {"id": "doing", "name": "Doing", "color": "#3b82f6"},
                {"id": "review", "name": "Review", "color": "#f97316"},
                {"id": "done", "name": "Done", "color": "#10b981"},
            ],
        ],
        "tasks": [
            (
                "Finalize Campaign Positioning & Hero Landing Copy",
                "Clarify core value propositions, objection handling, and primary CTA.\nWire UTM tracking parameters across paid channels.",
                "red",
                ["purple"],
                [
                    ("Messaging", ["Draft hero headline and 3 benefit pillars", "Add customer proof and pricing FAQ"]),
                    ("Analytics", ["Verify GA4 & Meta conversion pixels", "Test mobile CTA visibility above the fold"]),
                ],
            ),
            (
                "Design Feature Spotlight & Problem-Solution Carousel",
                "Produce 6 clean visual slides comparing manual vs automated workflows.\nExport high-DPI PNG assets for LinkedIn and Instagram.",
                "orange",
                ["purple"],
                [
                    ("Design Production", ["Keep headline under 15 words per slide", "Verify brand contrast and safe margins"]),
                ],
            ),
            (
                "Configure 4-Part Lifecycle Email Onboarding Flow",
                "Build automated Day 0, Day 2, Day 5, and Day 10 trial emails.\nPersonalize subject lines by business vertical.",
                "yellow",
                ["blue"],
                [
                    ("Email Ops", ["Connect signup webhook trigger", "Verify plain-text fallback and unsubscribe link"]),
                ],
            ),
            (
                "Audit On-Page SEO, Structured Schema & Web Vitals",
                "Convert hero images to WebP, fix canonical tags, and embed JSON-LD.\nReach >92 mobile Lighthouse performance score.",
                "yellow",
                ["blue"],
                [
                    ("SEO Audit", ["Update meta descriptions and OG tags", "Submit refreshed XML sitemap"]),
                ],
            ),
            (
                "Publish Content Calendar & Weekly ROAS Scorecard",
                "Schedule evergreen queue slots and track weekly CPL/CAC.\nPause underperforming ad sets after 7-day learning window.",
                "green",
                ["blue"],
                [
                    ("Reporting", ["Compile CTR and trial-to-paid metrics", "Flag top 2 creatives for budget scaling"]),
                ],
            ),
        ],
    },
    {
        "domain": "ecommerce",
        "topics": [
            "an e-commerce checkout and payment gateway rollout",
            "a multi-vendor storefront and order-tracking platform",
            "launching a restaurant online ordering and delivery board",
        ],
        "columns_variants": [
            [
                {"id": "todo", "name": "To Do", "color": "#6b7280"},
                {"id": "doing", "name": "Doing", "color": "#3b82f6"},
                {"id": "testing", "name": "Checkout QA", "color": "#eab308"},
                {"id": "done", "name": "Done", "color": "#10b981"},
            ],
        ],
        "tasks": [
            (
                "Verify Payment Gateway Callback & Webhook Signatures",
                "Validate HMAC signatures and idempotency keys on callbacks.\nHandle pending, refunded, and partial failure states safely.",
                "red",
                ["blue"],
                [
                    ("Checkout Security", ["Verify webhook HMAC validation", "Test duplicate callback idempotency", "Log refund audit events"]),
                ],
            ),
            (
                "Launch Coupon Engine & Delivery Zone Pricing",
                "Support fixed, percentage, and minimum-spend promo codes.\nDisplay itemized subtotal and delivery fees clearly.",
                "orange",
                ["purple"],
                [
                    ("Cart Rules", ["Validate promo expiry and max uses", "Verify delivery fee zone lookup"]),
                ],
            ),
            (
                "Embed AI Order Assistant & Live Handoff Widget",
                "Connect catalog search, order status lookup, and support escalation.\nVerify English, Bangla, and Banglish order routing.",
                "yellow",
                ["purple"],
                [
                    ("Widget QA", ["Confirm async script load under 150ms", "Test fallback to live support chat"]),
                ],
            ),
            (
                "Sync Order Confirmation & Dispatch Notifications",
                "Send instant receipt email and SMS notifications on dispatch.\nVerify clean HTML-escaped customer fields.",
                "green",
                ["blue"],
                [
                    ("Notifications", ["Test order placed confirmation template", "Verify retry queue on transient failure"]),
                ],
            ),
        ],
    },
    {
        "domain": "game_dev",
        "topics": [
            "an Unreal Engine FPS game prototype sprint",
            "a 3D game development milestone board",
            "building combat mechanics, lighting, and audio in a game build",
        ],
        "columns_variants": [
            [
                {"id": "backlog", "name": "Backlog", "color": "#6b7280"},
                {"id": "todo", "name": "To Do", "color": "#3b82f6"},
                {"id": "doing", "name": "In Engine", "color": "#f97316"},
                {"id": "playtest", "name": "Playtest", "color": "#eab308"},
                {"id": "done", "name": "Done", "color": "#10b981"},
            ],
        ],
        "tasks": [
            (
                "Configure Player Blueprint Input & Weapon Aiming",
                "Bind movement, sprint, crouch, and fire input actions cleanly.\nAlign first-person camera arms and weapon socket.",
                "red",
                ["blue"],
                [
                    ("Blueprint Setup", ["Create Enhanced Input mapping context", "Wire fire trigger and reload keybinding"]),
                ],
            ),
            (
                "Block Out Arena Terrain & Import PBR Props",
                "Shape tactical cover lanes, sightlines, and player spawn points.\nBake static lighting and optimize LOD budgets for 60 FPS.",
                "orange",
                ["purple"],
                [
                    ("Environment Art", ["Place cover geometry and ramps", "Verify texture streaming memory budget"]),
                ],
            ),
            (
                "Implement Projectile Trace, Targets & Match Timer",
                "Spawn muzzle FX, raycast hit detection, and live target counter.\nTrigger victory/timeout summary when round timer ends.",
                "red",
                ["blue"],
                [
                    ("Gameplay Loop", ["Hook target hit confirmation marker", "Build countdown timer HUD widget"]),
                ],
            ),
            (
                "Mix Spatial Weapon Audio & Footstep Sound Cues",
                "Configure distance attenuation, reload clicks, and surface footsteps.\nNormalize master mix peak headroom.",
                "green",
                ["purple"],
                [
                    ("Audio Integration", ["Attach sound cues to anim notifies", "Verify stereo spatialization"]),
                ],
            ),
        ],
    },
    {
        "domain": "training_ops",
        "topics": [
            "a developer onboarding and internship training board",
            "a WordPress website build and launch checklist",
            "a software QA testing and release sign-off workflow",
            "a customer support & SLA escalation Kanban board",
        ],
        "columns_variants": [
            [
                {"id": "todo", "name": "To Do", "color": "#6b7280"},
                {"id": "doing", "name": "Doing", "color": "#3b82f6"},
                {"id": "review", "name": "Mentor Review", "color": "#eab308"},
                {"id": "done", "name": "Approved", "color": "#10b981"},
            ],
            [
                {"id": "week-1", "name": "Week 1", "color": "#06b6d4"},
                {"id": "week-2", "name": "Week 2", "color": "#3b82f6"},
                {"id": "review", "name": "Review", "color": "#a855f7"},
                {"id": "done", "name": "Done", "color": "#10b981"},
            ],
        ],
        "tasks": [
            (
                "Semantic HTML5 & Modern CSS Grid Foundations",
                "Build accessible sections using semantic landmarks.\nUse Flexbox and Grid without fixed pixel overflow bugs.",
                "orange",
                ["blue"],
                [
                    ("Frontend Drill", ["Use header, nav, main, and section tags", "Verify 3 responsive breakpoints"]),
                ],
            ),
            (
                "JavaScript DOM State & Event Handling Exercise",
                "Update task counters and filters cleanly from state arrays.\nHandle empty states and invalid inputs safely.",
                "red",
                ["blue"],
                [
                    ("Core JS", ["Render UI cleanly from state", "Verify browser console stays error-free"]),
                ],
            ),
            (
                "Peer Code Review & Merge Conflict Resolution",
                "Audit assigned PRs for edge cases, XSS escaping, and clarity.\nResolve branch rebase conflicts cleanly.",
                "yellow",
                ["purple"],
                [
                    ("PR Review", ["Check console warnings and null guards", "Verify unit tests pass after rebase"]),
                ],
            ),
            (
                "On-Page SEO, Caching & Final Handoff Check",
                "Configure meta tags, WebP compression, and HTTPS redirects.\nRun full broken-link check prior to handoff.",
                "green",
                ["purple"],
                [
                    ("Pre-Launch QA", ["Set canonical tags and XML sitemap", "Verify contact form delivery"]),
                ],
            ),
        ],
    },
]

# Strictly held-out blueprints used ONLY for eval split to test true generalization
EVAL_BLUEPRINTS: list[dict[str, Any]] = [
    {
        "domain": "cybersecurity",
        "topics": [
            "a web application penetration test and WAF hardening sprint",
            "fixing OWASP Top 10 vulnerabilities and DDoS mitigation",
            "running a SOC compliance and TLS hardening audit",
        ],
        "columns_variants": [
            [
                {"id": "triage", "name": "Triage", "color": "#a855f7"},
                {"id": "remediate", "name": "Remediation", "color": "#ef4444"},
                {"id": "retest", "name": "Retest", "color": "#eab308"},
                {"id": "verified", "name": "Verified Safe", "color": "#10b981"},
            ],
        ],
        "tasks": [
            (
                "Patch SQL Injection & Enforce Prepared Statements",
                "Audit legacy PHP endpoints and replace string concatenation with PDO bindings.\nVerify zero injection findings under sqlmap baseline.",
                "red",
                ["blue"],
                [
                    ("AppSec Fix", ["Convert raw SQL queries to prepared statements", "Add strict input type casting"]),
                    ("Verification", ["Run automated DAST re-scan", "Verify clean audit log entry"]),
                ],
            ),
            (
                "Deploy Cloudflare WAF Rules & Rate Limits",
                "Block credential stuffing bursts on login and reset routes.\nTune challenge thresholds to prevent false positives.",
                "red",
                ["purple"],
                [
                    ("Edge Defense", ["Enable managed OWASP core ruleset", "Configure 20 req/min auth rate limit"]),
                ],
            ),
            (
                "Rotate API Secrets & Tighten CSP Headers",
                "Move exposed tokens to server-side .env vault and restrict script-src.\nEnable HSTS preload across subdomains.",
                "orange",
                ["blue"],
                [
                    ("Header Hardening", ["Add Content-Security-Policy and X-Frame-Options", "Revoke old test credentials"]),
                ],
            ),
            (
                "Deliver Executive Vulnerability Closure Report",
                "Compile before/after remediation metrics and CVSS score reductions.",
                "green",
                ["purple"],
                [
                    ("Documentation", ["Summarize fixed Critical and High findings", "Archive pentest sign-off PDF"]),
                ],
            ),
        ],
    },
    {
        "domain": "logistics_ops",
        "topics": [
            "a cold-chain fleet dispatch and warehouse routing rollout",
            "launching real-time parcel tracking and hub SLA dashboards",
        ],
        "columns_variants": [
            [
                {"id": "todo", "name": "Queued", "color": "#6b7280"},
                {"id": "doing", "name": "In Build", "color": "#3b82f6"},
                {"id": "pilot", "name": "Hub Pilot", "color": "#f97316"},
                {"id": "done", "name": "Rolled Out", "color": "#10b981"},
            ],
        ],
        "tasks": [
            (
                "Integrate GPS Telemetry & Cold-Storage Temp Alerts",
                "Stream vehicle coordinates and reefer temperature every 30s.\nTrigger SMS escalation if cabin rises above threshold.",
                "red",
                ["blue"],
                [
                    ("Telemetry Pipeline", ["Ingest MQTT sensor frames", "Add threshold breach alert rule"]),
                ],
            ),
            (
                "Optimize Multi-Stop Courier Route Dispatch",
                "Group deliveries by zone window and vehicle weight limit.\nReduce empty return mileage across regional hubs.",
                "orange",
                ["purple"],
                [
                    ("Routing Engine", ["Validate capacity constraint solver", "Export driver manifest sheet"]),
                ],
            ),
            (
                "Launch Proof-of-Delivery Signature App",
                "Capture recipient OTP/photo signature offline and sync on reconnect.",
                "yellow",
                ["blue"],
                [
                    ("Mobile Sync", ["Implement offline queue storage", "Verify timestamped photo upload"]),
                ],
            ),
            (
                "Publish Weekly Hub SLA & On-Time Scorecard",
                "Compare planned vs actual hub departure and delivery rates.",
                "green",
                ["blue"],
                [
                    ("KPI Review", ["Compute 98% SLA adherence chart", "Export regional delay breakdown"]),
                ],
            ),
        ],
    },
]

BILINGUAL_GENERATE_TEMPLATES = [
    {
        "lang": "bn",
        "prompts": [
            "একটি {proj} প্রজেক্টের জন্য {ncols} কলামের কানবান বোর্ড JSON তৈরি করো যেখানে প্রায়োরিটি লেবেল, ডিউ ডেট এবং গ্রুপড চেকলিস্ট থাকবে।",
            "{proj} পরিচালনার জন্য একটি সম্পূর্ণ Softsasi কানবান বোর্ড বানিয়ে দাও (হেক্স কালার, চেকলিস্ট ও ডেডলাইনসহ)।",
        ],
        "projects": [
            ("সফটওয়্যার লঞ্চ ও মার্কেটিং", "সফটওয়্যার লঞ্চ ও মার্কেটিং বোর্ড"),
            ("ইআরপি ও ইনভয়েসিং সিস্টেম", "ইআরপি রোলআউট ওয়ার্কস্পেস"),
            ("ই-কমার্স ওয়েবসাইট ও পেমেন্ট", "ই-কমার্স স্টোর লঞ্চ বোর্ড"),
            ("ওয়েব ডেভেলপমেন্ট ইন্টার্নশিপ", "ওয়েব ডেভেলপমেন্ট স্প্রিন্ট ট্র্যাকার"),
        ],
        "columns": [
            {"id": "todo", "name": "করণীয়", "color": "#6b7280"},
            {"id": "doing", "name": "চলমান", "color": "#3b82f6"},
            {"id": "review", "name": "রিভিউ", "color": "#eab308"},
            {"id": "done", "name": "সম্পন্ন", "color": "#10b981"},
        ],
        "task_sets": [
            [
                ("ল্যান্ডিং পেজ ও পেমেন্ট চেকআউট ফাইনাল করা", "মোবাইল রেসপন্সিভ UI এবং পেমেন্ট গেটওয়ে কলব্যাক যাচাই করা।\nপ্রোডাকশন লাইভের আগে নিরাপত্তা পরীক্ষা সম্পন্ন করা।", "doing", ["red", "blue"], False, 2, [("টেকনিক্যাল চেকলিস্ট", ["মোবাইল ও ডেস্কটপ টেস্ট", "পেমেন্ট ওয়েবহুক ভেরিফাই", "স্পিড অপটিমাইজেশন"])]),
                ("লঞ্চ ক্যাম্পেইন ও কন্টেন্ট ক্যালেন্ডার প্রস্তুত", "প্রথম সপ্তাহের জন্য ৬টি প্রোমোশনাল পোস্ট ও ডেমো ভিডিও তৈরি করা।", "todo", ["orange", "purple"], False, 5, [("কন্টেন্ট প্রোডাকশন", ["ফিচার ব্যানার ডিজাইন", "বাংলা ও ইংরেজি ক্যাপশন লেখা"])]),
                ("সাপোর্ট গাইড ও FAQ ডকুমেন্টেশন", "নতুন ইউজারদের জন্য অনবোর্ডিং গাইড তৈরি করা।", "review", ["green"], False, 8, [("ডকুমেন্টেশন", ["ইউজার ম্যানুয়াল আপলোড", "সাপোর্ট টিম ব্রিফিং"])]),
                ("ডোমেইন ও SSL সার্টিফিকেট সেটআপ", "কাস্টম ডোমেইন ও HTTPS এনফোর্সমেন্ট সম্পন্ন হয়েছে।", "done", ["green", "blue"], True, None, [("ইনফ্রাস্ট্রাকচার", ["DNS রেকর্ড যাচাই", "অটো SSL রিনিউয়াল চালু"])]),
            ],
            [
                ("ডাটাবেজ স্কিমা ও API সিকিউরিটি অডিট", "মাল্টি-টেন্যান্ট অথেনটিকেশন এবং রোল-বেসড এক্সেস চেক করা।\nডাবল-এন্ট্রি লেজার ভ্যালিডেশন যুক্ত করা।", "todo", ["red", "blue"], False, 3, [("ব্যাকএন্ড অডিট", ["JWT ও RBAC চেক", "স্কিমা মাইগ্রেশন টেস্ট"])]),
                ("রিপোর্ট এক্সপোর্ট ও ইনভয়েস PDF জেনারেটর", "VAT হিসাব ও বাংলা/ইংরেজি ইনভয়েস টেমপ্লেট তৈরি করা।", "doing", ["orange", "purple"], False, 6, [("বিলিং মডিউল", ["PDF লেআউট ফিক্স", "পেমেন্ট স্ট্যাটাস সিঙ্ক"])]),
                ("স্টেজিং QA ও ফাইনাল রিলিজ অনুমোদন", "সবগুলো মডিউলের ইন্টিগ্রেশন টেস্ট সম্পন্ন হয়েছে।", "done", ["green"], True, None, [("রিলিজ চেক", ["কনসোল এরর চেক", "ব্যাকআপ কনফার্ম"])]),
            ],
        ],
    },
    {
        "lang": "banglish",
        "prompts": [
            "Amar {proj} er jonno ekta {ncols} column er Kanban board JSON banai dao, urgent kaj gulo red label ar medium gulo orange label diyo.",
            "{proj} niye ekta clean Softsasi Kanban workspace plan kore dao with checklists and dueDate.",
        ],
        "projects": [
            ("Softsasi Store Order AI", "Softsasi Store Order AI Board"),
            ("Agency Client Delivery", "Agency Client Delivery Sprint"),
            ("Next-Gen SaaS Launch", "SaaS Beta Release Tracker"),
        ],
        "columns": [
            {"id": "todo", "name": "To Do", "color": "#6b7280"},
            {"id": "doing", "name": "Doing", "color": "#3b82f6"},
            {"id": "review", "name": "Review", "color": "#f97316"},
            {"id": "done", "name": "Done", "color": "#10b981"},
        ],
        "task_sets": [
            [
                ("Payment Callback & Auto-Confirmation Fix", "Webhook verify kore pending order automatic Paid status e update kora.\nDuplicate callback guard add kora.", "doing", ["red", "blue"], False, 2, [("Backend Security", ["Verify webhook HMAC signature", "Update order status atomically", "Log failed retries"])]),
                ("AI Support Widget & Bangla NLU Testing", "Storefront e widget load time optimize kora ar EN/BN/Banglish order test kora.", "todo", ["orange", "purple"], False, 4, [("QA Checklist", ["Test cart & promo code logic", "Test human agent handoff"])]),
                ("Delivery Charge Calculator & Invoice PDF", "Dhaka ar Kushtia zone fee rules configure kora hoyeche.", "done", ["green", "blue"], True, None, [("Pricing Config", ["Verify zone calculation", "Check PDF alignment"])]),
            ],
        ],
    },
]

CUSTOM_COLUMN_PRESETS = [
    [
        {"id": "backlog", "name": "Backlog", "color": "#6b7280"},
        {"id": "active-work", "name": "Active Work", "color": "#06b6d4"},
        {"id": "qa-review", "name": "QA Review", "color": "#a855f7"},
        {"id": "shipped", "name": "Shipped", "color": "#10b981"},
    ],
    [
        {"id": "intake", "name": "Intake", "color": "#6b7280"},
        {"id": "in-build", "name": "In Build", "color": "#3b82f6"},
        {"id": "blocked", "name": "Blocked", "color": "#ef4444"},
        {"id": "uat", "name": "UAT Sign-Off", "color": "#eab308"},
        {"id": "live", "name": "Live", "color": "#10b981"},
    ],
    [
        {"id": "todo", "name": "To Do", "color": "#6b7280"},
        {"id": "doing", "name": "Doing", "color": "#ec4899"},
        {"id": "done", "name": "Done", "color": "#10b981"},
    ],
    [
        {"id": "backlog", "name": "Backlog", "color": "#a855f7"},
        {"id": "todo", "name": "To Do", "color": "#6b7280"},
        {"id": "doing", "name": "Doing", "color": "#3b82f6"},
        {"id": "review", "name": "Review", "color": "#f97316"},
        {"id": "resources", "name": "Resources", "color": "#eab308"},
        {"id": "done", "name": "Done", "color": "#10b981"},
    ],
]


def iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")


def random_base_dt() -> datetime:
    base = datetime(2026, 10, 1, 8, 0, tzinfo=timezone.utc)
    return base + timedelta(days=RNG.randint(0, 120), hours=RNG.randint(0, 12), minutes=RNG.choice([0, 15, 30, 45]))


def make_grouped_checklist(
    groups: list[tuple[str, list[str]]], all_done: bool = False, partial: bool = False
) -> list[dict[str, Any]]:
    out = []
    for gname, items in groups:
        built_items = []
        for idx, text in enumerate(items):
            done = True if all_done else (idx == 0 if partial and len(items) > 1 else False)
            built_items.append({"text": text, "isCompleted": done, "assignedMembers": []})
        out.append({"name": gname, "assignedMembers": [], "items": built_items})
    return out


SYNTH_DOMAIN_PARTS: dict[str, tuple[list[str], list[str], list[str]]] = {
    "web_dev": (
        ["Implement", "Refactor", "Harden", "Optimize", "Verify", "Deploy"],
        ["OAuth2 Session Handler", "GraphQL Schema Gateway", "Role Permission Guard", "Kanban Drag-Drop Store", "Webhook Retry Queue", "SSR Asset Pipeline", "Notification Stream", "Tenant Isolation Layer"],
        ["for Staging v2", "with Rate Limiting", "and Mobile Support", "for High Concurrency", "with Unit Tests", "across API v3"],
    ),
    "ai_ml": (
        ["Curate", "Benchmark", "Quantize", "Fine-Tune", "Evaluate", "Deploy"],
        ["JSONL Eval Harness", "LoRA Rank Sweep", "GGUF Dynamic Matrix", "Inference Grammar Mask", "Prompt Regression Suite", "Tokenizer Chat Template", "VRAM Profiler", "Tool-Call Parser"],
        ["under 4K Context", "on Dual T4 GPUs", "for Production API", "with Latency SLA", "across EN/BN Splits", "v2"],
    ),
    "erp_saas": (
        ["Reconcile", "Automate", "Migrate", "Validate", "Audit", "Enable"],
        ["General Ledger Export", "Multi-Branch Stock Sync", "VAT Invoice Batch", "Vendor Payable Aging", "POS Shift Settlement", "Payroll Approval Rule", "Purchase Order Flow", "Warehouse Transfer Log"],
        ["for Q4 Close", "across Retail Branches", "with Audit Trail", "and CSV Export", "for Multi-Tenant DB"],
    ),
    "marketing": (
        ["Launch", "Design", "Schedule", "A/B Test", "Optimize", "Publish"],
        ["Onboarding Drip Flow", "Hero Conversion Funnel", "LinkedIn Carousel Pack", "SEO Landing Cluster", "Referral Promo Banner", "Webinar Registration Page", "Product Walkthrough Reel", "Case Study PDF"],
        ["for Product Release", "with UTM Tracking", "for Enterprise Leads", "with Bilingual Copy", "for Q1 Growth"],
    ),
    "ecommerce": (
        ["Verify", "Configure", "Streamline", "Test", "Monitor", "Roll Out"],
        ["Checkout Payment Webhook", "Zone Delivery Tariff", "Coupon Stacking Guard", "Express Cart Drawer", "Order Dispatch Alert", "Live Order Tracker", "Refund Approval Hook", "COD Fraud Check"],
        ["on Storefront", "for Mobile Checkout", "with Retry Guard", "across Multi-Vendor Carts"],
    ),
    "game_dev": (
        ["Prototype", "Polish", "Profile", "Tune", "Animate", "Test"],
        ["Player Camera Rig", "Weapon Recoil Curve", "NavMesh AI Patrol", "Match Countdown HUD", "Arena Collision Mesh", "Spatial Audio Bus", "LOD Texture Atlas", "Hitbox Trace System"],
        ["for 60 FPS Target", "in Vertical Slice", "for Playtest Build", "with Input Prompts"],
    ),
    "training_ops": (
        ["Complete", "Review", "Document", "Validate", "Standardize", "Deliver"],
        ["Semantic Grid Exercise", "Async State Challenge", "Git Rebase Walkthrough", "REST Error Handling Lab", "Core Web Vitals Audit", "PR Security Checklist", "Staging Runbook", "Client Handoff Pack"],
        ["for Cohort Sprint", "with Mentor Sign-Off", "and Code Coverage", "before Friday Demo"],
    ),
    "cybersecurity": (
        ["Patch", "Enforce", "Rotate", "Simulate", "Audit", "Harden"],
        ["CSP & HSTS Headers", "SQL Prepared Queries", "WAF Bot Challenge Rules", "TLS Cipher Suite", "API Token Vault", "RBAC Boundary Tests", "Auth Brute-Force Limit", "Dependency CVE Scan"],
        ["across Public Endpoints", "for SOC Compliance", "under Penetration Retest", "prior to Audit"],
    ),
    "logistics_ops": (
        ["Integrate", "Calibrate", "Dispatch", "Validate", "Track", "Monitor"],
        ["Cold-Chain Temp Alerts", "GPS Fleet Telemetry", "Offline POD Signature", "Multi-Stop Zone Router", "Hub Departure SLA Feed", "Carrier Manifest Sync", "Weight Capacity Solver", "Delay Escalation Rule"],
        ["for Regional Hubs", "with Real-Time Sync", "across Night Routes", "for Pilot Launch"],
    ),
}


def synthesize_diverse_task(domain: str) -> tuple[str, str, str, list[str], list[tuple[str, list[str]]]]:
    verbs, nouns, quals = SYNTH_DOMAIN_PARTS[domain]
    verb = RNG.choice(verbs)
    noun = RNG.choice(nouns)
    qual = RNG.choice(quals)
    title = f"{verb} {noun} {qual}"
    desc = (
        f"{verb} {noun.lower()} {qual.lower()} to meet sprint quality and schema requirements.\n"
        f"Verify edge cases, error handling, and downstream integration prior to sign-off."
    )
    prio = RNG.choice(["red", "orange", "yellow", "green"])
    extra = [RNG.choice(["blue", "purple"])]
    cl_groups = [
        (
            f"{noun} Execution",
            [
                f"Review requirements and {verb.lower()} {noun.lower()}",
                f"Run automated verification and edge-case checks {qual.lower()}",
                "Update status notes and confirm readiness for review",
            ],
        )
    ]
    if RNG.random() < 0.35:
        cl_groups.append(
            (
                "QA & Handoff",
                [
                    "Confirm zero console or validation errors",
                    "Document configuration changes cleanly",
                ],
            )
        )
    return title, desc, prio, extra, cl_groups


def make_board_from_blueprint(
    bp: dict[str, Any],
    clients: list[str],
    base_dt: datetime,
    num_tasks: int | None = None,
    with_due_dates: bool = True,
    with_checklists: bool = True,
    forced_labels: list[str] | None = None,
    custom_cols: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    cols = copy.deepcopy(custom_cols if custom_cols is not None else RNG.choice(bp["columns_variants"]))
    col_ids = [c["id"] for c in cols]
    done_id = col_ids[-1]
    task_pool = copy.deepcopy(bp["tasks"])
    RNG.shuffle(task_pool)
    if num_tasks is None:
        num_tasks = RNG.randint(3, 5)

    chosen: list[Any] = []
    seen_titles: set[str] = set()
    for i in range(num_tasks):
        if i % 2 == 0 and task_pool:
            cand = task_pool.pop(0)
        else:
            cand = synthesize_diverse_task(bp["domain"])
        if cand[0] in seen_titles:
            cand = synthesize_diverse_task(bp["domain"])
        seen_titles.add(cand[0])
        chosen.append(cand)

    tasks = []
    col_order: dict[str, int] = {cid: 1000 for cid in col_ids}
    for idx, (title, desc, prio_label, extra_tags, cl_groups) in enumerate(chosen):
        if idx == len(chosen) - 1 and len(chosen) >= 3 and RNG.random() < 0.72:
            status = done_id
        else:
            status = col_ids[idx % max(1, len(col_ids) - 1)] if len(col_ids) > 1 else col_ids[0]
        is_done = status == done_id

        if forced_labels is not None:
            labels = list(forced_labels)
        else:
            # Teach clear priority mapping: red=high, orange/yellow=medium, green=low
            effective_prio = "green" if is_done and RNG.random() < 0.5 else prio_label
            labels = [effective_prio]
            if extra_tags and RNG.random() < 0.65:
                labels.append(RNG.choice(extra_tags))

        task: dict[str, Any] = {
            "title": title,
            "description": desc,
            "status": status,
            "labels": labels,
            "completed": is_done,
            "order": col_order[status],
            "checklists": []
            if (not with_checklists or (is_done and RNG.random() < 0.15))
            else make_grouped_checklist(
                cl_groups, all_done=is_done, partial=(not is_done and status != col_ids[0])
            ),
        }
        col_order[status] += 1000

        if with_due_dates and (not is_done or RNG.random() < 0.3):
            due_dt = base_dt + timedelta(days=RNG.randint(2, 24))
            task["dueDate"] = iso_utc(due_dt.replace(hour=17, minute=59, second=0))

        tasks.append(task)

    client_prefix = RNG.choice(clients)
    suffix = RNG.choice(["Sprint", "Workspace", "Roadmap", "Board", "Delivery", "Release"])
    return {
        "_softsasi_kanban_export": True,
        "version": 1,
        "exportedAt": iso_utc(base_dt),
        "boardName": f"{client_prefix} — {suffix}",
        "columns": cols,
        "tasks": tasks,
    }


def build_generate_example(is_eval: bool) -> tuple[str, str, str, str, dict[str, Any]]:
    base_dt = random_base_dt()
    blueprints = EVAL_BLUEPRINTS if is_eval else TRAIN_BLUEPRINTS
    clients = EVAL_CLIENTS if is_eval else TRAIN_CLIENTS
    r = RNG.random()

    # 1. Bilingual EN / BN / Banglish generation (~14%)
    if r < 0.14 and not is_eval:
        sc = RNG.choice(BILINGUAL_GENERATE_TEMPLATES)
        proj_prompt, board_title = RNG.choice(sc["projects"])
        cols = copy.deepcopy(sc["columns"])
        raw_tasks = RNG.choice(sc["task_sets"])
        tasks = []
        order_map: dict[str, int] = {}
        day_shift = RNG.randint(0, 5)
        for title, desc, status, labels, comp, due_off, cl_groups in raw_tasks:
            order_map[status] = order_map.get(status, 0) + 1000
            t: dict[str, Any] = {
                "title": title,
                "description": desc,
                "status": status,
                "labels": list(labels),
                "completed": comp,
                "order": order_map[status],
                "checklists": make_grouped_checklist(cl_groups, all_done=comp),
            }
            if due_off is not None:
                t["dueDate"] = iso_utc((base_dt + timedelta(days=due_off + day_shift)).replace(hour=17, minute=59))
            tasks.append(t)
        board = {
            "_softsasi_kanban_export": True,
            "version": 1,
            "exportedAt": iso_utc(base_dt),
            "boardName": f"{board_title} ({base_dt.strftime('%b %Y')})",
            "columns": cols,
            "tasks": tasks,
        }
        prompt = RNG.choice(sc["prompts"]).format(proj=proj_prompt, ncols=len(cols)) + f" (Target kickoff: {base_dt.strftime('%Y-%m-%d')})"
        return "bilingual", "generate_multilingual", sc["lang"], prompt, board

    bp = RNG.choice(blueprints)
    topic = RNG.choice(bp["topics"])
    mode = RNG.random()

    # 2. Strict Priority-Mapping Prompt (~22%)
    if mode < 0.22:
        prio_choice = RNG.choice([
            ("high", ["red"], "high priority using the `\"red\"` label"),
            ("medium", ["orange"], "medium priority using the `\"orange\"` label"),
            ("medium_yellow", ["yellow"], "medium priority using the `\"yellow\"` label"),
            ("low", ["green"], "low priority using the `\"green\"` label"),
        ])
        board = make_board_from_blueprint(
            bp, clients, base_dt, num_tasks=RNG.randint(3, 4), with_due_dates=True, with_checklists=True, forced_labels=prio_choice[1]
        )
        prompt = RNG.choice([
            f"Create a Kanban board '{board['boardName']}' for {topic}. Mark every task as {prio_choice[2]}, include ISO due dates anchored after {base_dt.strftime('%Y-%m-%d')}, and add grouped checklists.",
            f"Generate a Softsasi Kanban board JSON for '{board['boardName']}' ({topic}) with {len(board['columns'])} hex columns and {len(board['tasks'])} tasks all tagged {prio_choice[1][0]} priority.",
        ])
        return bp["domain"], "generate_priority_constraint", "en", prompt, board

    # 3. Custom Hex Columns + Specific Names/Due-Date Toggle (~24%)
    if mode < 0.46:
        custom_cols = copy.deepcopy(RNG.choice(CUSTOM_COLUMN_PRESETS))
        with_due = RNG.random() < 0.55
        board = make_board_from_blueprint(
            bp, clients, base_dt, num_tasks=RNG.randint(3, 5), with_due_dates=with_due, with_checklists=True, custom_cols=custom_cols
        )
        col_spec = ", ".join(f"{c['name']} ({c['id']}, {c['color']})" for c in custom_cols)
        due_note = f"Include ISO due dates starting after {base_dt.strftime('%Y-%m-%d')}." if with_due else "Do not add due dates."
        prompt = (
            f"Build a {len(custom_cols)}-column Kanban board named '{board['boardName']}' for {topic}. "
            f"Use exact columns: {col_spec}. Add {len(board['tasks'])} tasks with grouped checklists and priority labels. {due_note}"
        )
        return bp["domain"], "generate_custom_columns", "en", prompt, board

    # 4. General Workspace Generation (~40%)
    n_tasks = RNG.randint(3, 5)
    board = make_board_from_blueprint(bp, clients, base_dt, num_tasks=n_tasks, with_due_dates=True, with_checklists=True)
    col_names = ", ".join(c["name"] for c in board["columns"])
    prompt = RNG.choice([
        f"Create a Softsasi Kanban board named '{board['boardName']}' for {topic} with {len(board['columns'])} columns ({col_names}) and {len(board['tasks'])} actionable tasks, grouped checklists, priority labels, and ISO due dates starting from {base_dt.strftime('%Y-%m-%d')}.",
        f"Plan {topic} inside board '{board['boardName']}' ({base_dt.strftime('%Y-%m-%d')}). Generate {len(board['tasks'])} tasks across columns [{col_names}] with realistic checklist groups and priority mapping.",
        f"Generate a complete Kanban export JSON for '{board['boardName']}' covering {topic} ({len(board['tasks'])} tasks, hex columns, dueDate, labels, checklists).",
    ])
    return bp["domain"], "generate_new", "en", prompt, board


def format_base_json(board: dict[str, Any]) -> str:
    if RNG.random() < 0.72:
        return json.dumps(board, indent=2, ensure_ascii=False)
    return json.dumps(board, separators=(",", ":"), ensure_ascii=False)


def wrap_modify_user_prompt(base_str: str, instr: str) -> str:
    return (
        f"Here is the existing Kanban JSON board:\n{base_str}\n\n"
        f"Now, perform this modification/addition on it: {instr}\n"
        f"Return the updated full JSON board."
    )


def build_modify_example(is_eval: bool) -> tuple[str, str, str, str, dict[str, Any]]:
    base_dt = random_base_dt()
    blueprints = EVAL_BLUEPRINTS if is_eval else TRAIN_BLUEPRINTS
    clients = EVAL_CLIENTS if is_eval else TRAIN_CLIENTS
    bp = RNG.choice(blueprints)
    board = make_board_from_blueprint(bp, clients, base_dt, num_tasks=RNG.randint(3, 5), with_due_dates=True, with_checklists=True)

    mod_kind = RNG.random()

    # 1. Legacy export cleanup & repair (~22%) — mirrors real Firebase legacy bugs
    if mod_kind < 0.22:
        corrupted = copy.deepcopy(board)
        color_name_map = {v: k for k, v in HEX_PALETTE.items()}
        for col in corrupted["columns"]:
            if col["color"] in color_name_map and RNG.random() < 0.8:
                col["color"] = color_name_map[col["color"]]

        fixed = copy.deepcopy(board)
        legacy_due_str = (base_dt + timedelta(days=6)).strftime("%B %d, %Y at 11:59:00 PM UTC+6")
        fixed_due_iso = iso_utc((base_dt + timedelta(days=6)).replace(hour=17, minute=59, second=0))
        for idx, t in enumerate(corrupted["tasks"]):
            if t.get("checklists"):
                flat_items = []
                for g in t["checklists"]:
                    for it in g["items"]:
                        flat_items.append({"text": it["text"], "isCompleted": it["isCompleted"]})
                t["checklists"] = flat_items[:4]
                fixed["tasks"][idx]["checklists"] = [{
                    "name": "Checklist",
                    "assignedMembers": [],
                    "items": [
                        {"text": it["text"], "isCompleted": it["isCompleted"], "assignedMembers": []}
                        for it in flat_items[:4]
                    ],
                }]
            if "\n" in t["description"]:
                t["description"] = "<p>" + t["description"].replace("\n", "<br>") + "</p>"
            if t.get("dueDate"):
                t["dueDate"] = legacy_due_str
                fixed["tasks"][idx]["dueDate"] = fixed_due_iso
            # Legacy task.priority field -> clean labels mapping (red/orange/green)
            if t.get("labels") and any(l in {"red", "orange", "yellow", "green"} for l in t["labels"]) and RNG.random() < 0.45:
                prio_map = {"red": "high", "orange": "medium", "yellow": "medium", "green": "low"}
                p_lbl = next(l for l in t["labels"] if l in prio_map)
                t["priority"] = prio_map[p_lbl]
                t["labels"] = [l for l in t["labels"] if l != p_lbl]

        base_str = format_base_json(corrupted)
        instr = RNG.choice([
            "Repair this legacy board JSON for Softsasi Kanban import: convert named column colors to valid 6-digit hex codes, map priority strings into `labels` (`red`=high, `orange`/`yellow`=medium, `green`=low), convert flat checklists to grouped checklists (`name`, `assignedMembers`, `items`), strip HTML tags to plain text \\n, and normalize due dates to ISO 8601 UTC.",
            "Normalize this old Kanban export: replace color names with hex values, ensure priorities are mapped into `labels`, migrate flat checklist arrays to the grouped `{name, assignedMembers, items}` schema, remove HTML markup from descriptions, and convert readable dates to ISO strings.",
        ])
        return bp["domain"], "modify_repair_legacy", "en", wrap_modify_user_prompt(base_str, instr), fixed

    # 2. Add a new column + task cleanly preserving existing columns/tasks (~20%)
    if mod_kind < 0.42:
        base_str = format_base_json(board)
        updated = copy.deepcopy(board)
        candidates = [
            {"id": "blocked", "name": "Blocked", "color": "#ef4444"},
            {"id": "qa-testing", "name": "QA Testing", "color": "#06b6d4"},
            {"id": "security-audit", "name": "Security Audit", "color": "#a855f7"},
            {"id": "staging", "name": "Staging", "color": "#eab308"},
        ]
        existing_ids = {c["id"] for c in updated["columns"]}
        chosen_col = next((c for c in candidates if c["id"] not in existing_ids), {"id": "qa-gate", "name": "QA Gate", "color": "#06b6d4"})
        updated["columns"].insert(max(0, len(updated["columns"]) - 1), chosen_col)

        extra_title = f"{chosen_col['name']} Sign-Off — {updated['boardName']}"
        due_days = RNG.randint(3, 8)
        extra_task = {
            "title": extra_title,
            "description": f"Execute required checks before items leave {chosen_col['name']}.\nRecord blockers, test results, and sign-off notes.",
            "status": chosen_col["id"],
            "labels": ["red", "blue"],
            "completed": False,
            "order": 1000,
            "checklists": make_grouped_checklist([
                (f"{chosen_col['name']} Verification", [
                    "Verify acceptance criteria match specification",
                    "Confirm negative and edge cases pass",
                    "Approve transition to final stage",
                ])
            ]),
            "dueDate": iso_utc((base_dt + timedelta(days=due_days)).replace(hour=17, minute=59, second=0)),
        }
        updated["tasks"].append(extra_task)
        instr = f"Add a '{chosen_col['name']}' column (`id`: '{chosen_col['id']}', `color`: '{chosen_col['color']}') right before the final column, and create one high-priority (`red`, `blue`) task '{extra_title}' inside it with a grouped checklist and dueDate {due_days} days after `exportedAt`. Keep all existing columns and tasks untouched."
        return bp["domain"], "modify_add_column_task", "en", wrap_modify_user_prompt(base_str, instr), updated

    # 3. Forward completion OR backward reopen (~20%)
    if mod_kind < 0.62:
        done_id = board["columns"][-1]["id"]
        done_name = board["columns"][-1]["name"]
        reopen = RNG.random() < 0.3 and any(t["status"] == done_id for t in board["tasks"])
        if reopen:
            done_idxs = [i for i, t in enumerate(board["tasks"]) if t["status"] == done_id]
            target_idx = RNG.choice(done_idxs)
            prev_col = board["columns"][max(0, len(board["columns"]) - 2)]
            base_str = format_base_json(board)
            updated = copy.deepcopy(board)
            t = updated["tasks"][target_idx]
            t["status"] = prev_col["id"]
            t["completed"] = False
            if t.get("checklists"):
                t["checklists"][-1]["items"][-1]["isCompleted"] = False
            if "red" not in t["labels"]:
                t["labels"] = ["red"] + [l for l in t["labels"] if l not in {"green", "orange", "yellow"}]
            instr = f"Reopen task '{t['title']}' by moving it from `{done_id}` back to `{prev_col['id']}`, setting `completed` to false, marking the last checklist item unchecked, and escalating its priority label to `\"red\"`. Keep all other tasks unchanged."
            return bp["domain"], "modify_reopen_task", "en", wrap_modify_user_prompt(base_str, instr), updated
        else:
            inc = [i for i, t in enumerate(board["tasks"]) if not t["completed"] and t["status"] != done_id]
            if not inc:
                board["tasks"][0]["status"] = board["columns"][0]["id"]
                board["tasks"][0]["completed"] = False
                inc = [0]
            target_idx = RNG.choice(inc)
            base_str = format_base_json(board)
            updated = copy.deepcopy(board)
            t = updated["tasks"][target_idx]
            t["status"] = done_id
            t["completed"] = True
            for g in t.get("checklists", []):
                for it in g.get("items", []):
                    it["isCompleted"] = True
            instr = f"Move '{t['title']}' to '{done_name}' (`{done_id}`), set `completed` to true, and mark all of its checklist items completed. Preserve every other column and task."
            return bp["domain"], "modify_move_complete", "en", wrap_modify_user_prompt(base_str, instr), updated

    # 4. Priority remapping + due-date shift (~16%)
    if mod_kind < 0.78:
        base_str = format_base_json(board)
        updated = copy.deepcopy(board)
        shift_days = RNG.choice([3, 5, 7, 10])
        target_prio = RNG.choice([("high", "red"), ("medium", "orange")])
        for t in updated["tasks"]:
            if not t["completed"]:
                non_prio = [l for l in t["labels"] if l not in {"red", "orange", "yellow", "green"}]
                t["labels"] = [target_prio[1]] + non_prio
            if t.get("dueDate"):
                dt = datetime.fromisoformat(t["dueDate"].replace("Z", "+00:00")) + timedelta(days=shift_days)
                t["dueDate"] = iso_utc(dt)
        instr = f"Update all incomplete tasks to {target_prio[0]} priority (`\"{target_prio[1]}\"` label, preserving any `blue`/`purple` category tags) and shift all existing due dates forward by {shift_days} days."
        return bp["domain"], "modify_priority_dates", "en", wrap_modify_user_prompt(base_str, instr), updated

    # 5. Append checklist group OR prune completed tasks (~14%)
    if mod_kind < 0.92:
        if RNG.random() < 0.55 or sum(1 for t in board["tasks"] if not t["completed"]) < 2:
            base_str = format_base_json(board)
            updated = copy.deepcopy(board)
            target_task = updated["tasks"][0]
            new_group_name = RNG.choice(["Security & QA Sign-Off", "Production Verification", "Stakeholder Acceptance"])
            target_task["checklists"].append({
                "name": new_group_name,
                "assignedMembers": [],
                "items": [
                    {"text": "Verify edge cases and negative error handling", "isCompleted": False, "assignedMembers": []},
                    {"text": "Obtain sign-off before moving to Done", "isCompleted": False, "assignedMembers": []},
                ],
            })
            instr = f"Keep all columns and existing tasks intact, and add a new checklist group named '{new_group_name}' with 2 unchecked verification items to the first task '{target_task['title']}'."
            return bp["domain"], "modify_add_checklist_group", "en", wrap_modify_user_prompt(base_str, instr), updated
        else:
            # Prune completed tasks and re-sequence order cleanly per column
            base_str = format_base_json(board)
            updated = copy.deepcopy(board)
            updated["tasks"] = [t for t in updated["tasks"] if not t["completed"]]
            col_ord: dict[str, int] = {}
            for t in updated["tasks"]:
                col_ord[t["status"]] = col_ord.get(t["status"], 0) + 1000
                t["order"] = col_ord[t["status"]]
            instr = "Remove all completed tasks (`completed: true`) from the board, re-index `order` (1000, 2000...) per column for remaining active tasks, and preserve all columns."
            return bp["domain"], "modify_prune_completed", "en", wrap_modify_user_prompt(base_str, instr), updated

    # 6. Banglish / Bangla Modification request (~8%)
    base_str = format_base_json(board)
    updated = copy.deepcopy(board)
    t0 = updated["tasks"][0]
    t0["labels"] = ["red"] + [l for l in t0["labels"] if l not in {"red", "orange", "yellow", "green"}]
    if not any(c["id"] == "urgent-qa" for c in updated["columns"]):
        updated["columns"].insert(max(0, len(updated["columns"]) - 1), {"id": "urgent-qa", "name": "Urgent QA", "color": "#ef4444"})
    instr = RNG.choice([
        f"Ei JSON board e '{t0['title']}' task ta ke high priority (`red` label) koro ar final column er age ekta 'Urgent QA' (`urgent-qa`, `#ef4444`) column add kore dao.",
        f"এই বোর্ডে '{t0['title']}' টাস্কটিকে হাই প্রায়োরিটি (`red` লেবেল) করো এবং শেষ কলামের আগে একটি 'Urgent QA' (`urgent-qa`, `#ef4444`) কলাম যোগ করো। বাকি সব অপরিবর্তিত রাখো।",
    ])
    lang = "bn" if "এই বোর্ডে" in instr else "banglish"
    return bp["domain"], "modify_multilingual", lang, wrap_modify_user_prompt(base_str, instr), updated


def validate_kanban_board(board: dict[str, Any]) -> None:
    assert board.get("_softsasi_kanban_export") is True
    assert board.get("version") == 1
    assert isinstance(board.get("exportedAt"), str) and "T" in board["exportedAt"]
    datetime.fromisoformat(board["exportedAt"].replace("Z", "+00:00"))
    assert isinstance(board.get("boardName"), str) and board["boardName"].strip()

    cols = board.get("columns")
    assert isinstance(cols, list) and len(cols) >= 1
    col_ids: set[str] = set()
    for c in cols:
        cid = c["id"]
        assert isinstance(cid, str) and re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", cid), f"Bad col id: {cid!r}"
        assert cid not in col_ids, f"Duplicate col id: {cid}"
        col_ids.add(cid)
        assert isinstance(c["name"], str) and c["name"].strip()
        assert isinstance(c["color"], str) and re.fullmatch(r"#[0-9a-fA-F]{6}", c["color"]), f"Bad hex color: {c['color']!r}"

    tasks = board.get("tasks")
    assert isinstance(tasks, list) and len(tasks) >= 1
    for t in tasks:
        assert isinstance(t.get("title"), str) and t["title"].strip()
        desc = t.get("description", "")
        assert isinstance(desc, str)
        assert not re.search(r"<[a-zA-Z/][^>]*>", desc), f"HTML tag leaked in desc: {desc}"
        assert t["status"] in col_ids, f"Orphan task status {t['status']!r} not in {col_ids}"
        assert isinstance(t.get("labels"), list)
        for lbl in t["labels"]:
            assert lbl in VALID_LABELS, f"Invalid label: {lbl!r}"
        assert isinstance(t.get("completed"), bool)
        assert isinstance(t.get("order"), int)
        if "dueDate" in t and t["dueDate"] is not None:
            assert isinstance(t["dueDate"], str)
            datetime.fromisoformat(t["dueDate"].replace("Z", "+00:00"))
        cls = t.get("checklists")
        assert isinstance(cls, list)
        for cl in cls:
            assert isinstance(cl, dict)
            assert isinstance(cl.get("name"), str) and cl["name"].strip()
            assert isinstance(cl.get("assignedMembers"), list)
            assert isinstance(cl.get("items"), list) and len(cl["items"]) >= 1
            for it in cl["items"]:
                assert isinstance(it.get("text"), str) and it["text"].strip()
                assert isinstance(it.get("isCompleted"), bool)
                assert isinstance(it.get("assignedMembers"), list)


def build_split(n_target: int, prefix: str, is_eval: bool, seen_sigs: set[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    attempts = 0
    while len(rows) < n_target and attempts < n_target * 40:
        attempts += 1
        is_modify = (len(rows) % 2 == 1)
        if is_modify:
            domain, task_type, lang, user_msg, board = build_modify_example(is_eval=is_eval)
        else:
            domain, task_type, lang, user_msg, board = build_generate_example(is_eval=is_eval)

        assistant_json = json.dumps(board, indent=2, ensure_ascii=False)
        total_chars = len(SYSTEM_PROMPT) + len(user_msg) + len(assistant_json)
        if total_chars > MAX_ROW_CHARS:
            continue

        validate_kanban_board(board)
        sig = f"{task_type}|{user_msg}"
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        rows.append({
            "id": f"{prefix}-{len(rows)+1:04d}",
            "domain": domain,
            "task_type": task_type,
            "language": lang,
            "num_columns": len(board["columns"]),
            "num_tasks": len(board["tasks"]),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": assistant_json},
            ],
        })
    assert len(rows) == n_target, f"Only built {len(rows)}/{n_target} unique {prefix} rows (attempts={attempts})"
    return rows


def main() -> None:
    seen_sigs: set[str] = set()
    train_rows = build_split(TARGET_TRAIN, "train", is_eval=False, seen_sigs=seen_sigs)
    eval_rows = build_split(TARGET_EVAL, "eval", is_eval=True, seen_sigs=seen_sigs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with TRAIN_PATH.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with EVAL_PATH.open("w", encoding="utf-8") as f:
        for r in eval_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Strict read-back verification + PII leakage check across both files
    pii_pattern = re.compile(r"(hf_[A-Za-z0-9]{10,}|@gmail\.com|\+8801[0-9]{8}|Jamiul|Rasel Hosen|Tamanna|Tripty)", re.I)
    for path, exp_n in [(TRAIN_PATH, TARGET_TRAIN), (EVAL_PATH, TARGET_EVAL)]:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == exp_n
        char_lens = []
        task_types: dict[str, int] = {}
        langs: dict[str, int] = {}
        with_due = 0
        with_cl = 0
        total_tasks = 0
        for line in lines:
            assert not pii_pattern.search(line), f"PII leak detected in {path.name}"
            row = json.loads(line)
            msgs = row["messages"]
            assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
            assistant_txt = msgs[2]["content"]
            assert not assistant_txt.startswith("```"), "No markdown fence allowed"
            board = json.loads(assistant_txt)
            validate_kanban_board(board)
            char_lens.append(sum(len(m["content"]) for m in msgs))
            task_types[row["task_type"]] = task_types.get(row["task_type"], 0) + 1
            langs[row["language"]] = langs.get(row["language"], 0) + 1
            for t in board["tasks"]:
                total_tasks += 1
                if t.get("dueDate"):
                    with_due += 1
                if t.get("checklists"):
                    with_cl += 1
        avg_c = sum(char_lens) / len(char_lens)
        max_c = max(char_lens)
        print(
            f"{path.name}: {len(lines)} rows ({path.stat().st_size / 1024:.1f} KB) | "
            f"avg={avg_c:.0f} chars (~{avg_c/3.6:.0f} tok), max={max_c} chars (~{max_c/3.6:.0f} tok)"
        )
        print(f"  Tasks={total_tasks} (with_due={with_due}, with_checklists={with_cl}) | Langs={langs}")
        print(f"  Types={dict(sorted(task_types.items()))}")


if __name__ == "__main__":
    main()
