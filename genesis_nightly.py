"""
╔══════════════════════════════════════════════════════════════════════════════╗
║              NEXUS CAPITAL — GENESIS NIGHTLY CALIBRATION                    ║
║                                                                              ║
║  Reads Ghost trade data. Builds conditional probability tables.            ║
║  Forward Monte Carlo simulation. Writes calibration file.                  ║
║  FORGE reads this at daily reset → auto-evolves.                           ║
║                                                                              ║
║  Railway service: genesis-nightly                                           ║
║  Same project, same /data volume. Runs once at 00:05 ET.                   ║
║  Internal scheduler: sleep until 00:05, run pipeline, repeat.              ║
║                                                                              ║
║  Jorge Trujillo — Founder | Claude — AI Architect | March 2026              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import json
import logging
import math
import os
import random
import ssl
import time
import urllib.request
import urllib.parse
from datetime import datetime, date, timedelta, timezone
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("nexus.genesis")

GHOST_DIR = Path(os.environ.get("GHOST_DATA_PATH", "/data/ghost_intel")) / "trades"
EVIDENCE_DIR = Path(os.environ.get("EVIDENCE_PATH", "/data/evidence"))
CAL_DIR = Path(os.environ.get("GENESIS_CAL_PATH", "/data/genesis/calibration"))
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
TG_CHAT = os.environ.get("TELEGRAM_CHAT_ID", "5264397522")

_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE


def send_telegram(text):
    if not TG_TOKEN: return
    try:
        url = (f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage?"
               f"chat_id={TG_CHAT}&parse_mode=HTML&"
               f"text={urllib.parse.quote(text[:4000])}")
        req = urllib.request.Request(url, headers={"User-Agent": "NEXUS-Genesis/1.0"})
        urllib.request.urlopen(req, timeout=10, context=_SSL_CTX)
    except: pass


def utc_to_et(utc_dt):
    year = utc_dt.year
    m1 = datetime(year, 3, 1, tzinfo=timezone.utc)
    ds = (6 - m1.weekday()) % 7
    dst_start = (m1 + timedelta(days=ds + 7)).replace(hour=7)
    n1 = datetime(year, 11, 1, tzinfo=timezone.utc)
    dn = (6 - n1.weekday()) % 7
    dst_end = (n1 + timedelta(days=dn)).replace(hour=6)
    offset = 4 if dst_start <= utc_dt < dst_end else 5
    return utc_dt - timedelta(hours=offset)


def now_et():
    return utc_to_et(datetime.now(timezone.utc))


# ═══════════════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════════════

def load_ghost_trades(days=30):
    trades = []
    try:
        GHOST_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted(GHOST_DIR.glob("ghost_*.json"))[-days:]
        for f in files:
            try:
                with open(f) as fh:
                    data = json.load(fh)
                    if isinstance(data, list):
                        trades.extend(data)
            except: continue
    except Exception as e:
        logger.error("[GENESIS] Ghost load failed: %s", e)
    logger.info("[GENESIS] Loaded %d ghost trades", len(trades))
    return trades


def load_evidence(days=30):
    trades = []
    try:
        EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted(EVIDENCE_DIR.glob("evidence_*.json"))[-days:]
        for f in files:
            try:
                with open(f) as fh:
                    data = json.load(fh)
                    if isinstance(data, list):
                        trades.extend(data)
            except: continue
    except: pass
    logger.info("[GENESIS] Loaded %d evidence records", len(trades))
    return trades


# ═══════════════════════════════════════════════════════════════════════════════
# PROBABILITY TABLES
# ═══════════════════════════════════════════════════════════════════════════════

def build_probability_tables(trades):
    tables = {
        "priors": {},
        "regime_multipliers": {},
        "session_multipliers": {},
        "time_multipliers": {},
        "conviction_calibration": {},
    }

    by_setup = {}
    for t in trades:
        sid = t.get("setup_id", "")
        outcome = t.get("outcome", "")
        if not sid or outcome not in ("WIN", "LOSS"): continue
        if sid not in by_setup: by_setup[sid] = []
        by_setup[sid].append(t)

    for sid, st in by_setup.items():
        # P(win | setup) — min 50 trades
        if len(st) >= 50:
            wins = sum(1 for t in st if t["outcome"] == "WIN")
            tables["priors"][sid] = {"base_wr": round(wins/len(st), 4), "n_trades": len(st)}

        # P(win | setup, regime) — min 20
        regime_groups = {}
        for t in st:
            r = t.get("regime", "NORMAL")
            if r not in regime_groups: regime_groups[r] = []
            regime_groups[r].append(t)
        base_wr = tables["priors"].get(sid, {}).get("base_wr", 0.50)
        for regime, rt in regime_groups.items():
            if len(rt) >= 20:
                wins = sum(1 for t in rt if t["outcome"] == "WIN")
                mult = (wins/len(rt)) / base_wr if base_wr > 0 else 1.0
                if sid not in tables["regime_multipliers"]: tables["regime_multipliers"][sid] = {}
                tables["regime_multipliers"][sid][regime] = round(mult, 3)

        # P(win | setup, session) — min 15
        session_groups = {}
        for t in st:
            s = t.get("session", "RTH")
            if s not in session_groups: session_groups[s] = []
            session_groups[s].append(t)
        for session, strades in session_groups.items():
            if len(strades) >= 15:
                wins = sum(1 for t in strades if t["outcome"] == "WIN")
                mult = (wins/len(strades)) / base_wr if base_wr > 0 else 1.0
                if sid not in tables["session_multipliers"]: tables["session_multipliers"][sid] = {}
                tables["session_multipliers"][sid][session] = round(mult, 3)

        # P(win | setup, hour) — min 10
        hour_groups = {}
        for t in st:
            h = str(t.get("hour_et", ""))
            if h:
                if h not in hour_groups: hour_groups[h] = []
                hour_groups[h].append(t)
        for hour, ht in hour_groups.items():
            if len(ht) >= 10:
                wins = sum(1 for t in ht if t["outcome"] == "WIN")
                mult = (wins/len(ht)) / base_wr if base_wr > 0 else 1.0
                if sid not in tables["time_multipliers"]: tables["time_multipliers"][sid] = {}
                tables["time_multipliers"][sid][hour] = round(mult, 3)

    # Conviction calibration curve
    conv_groups = {"40-50": [], "50-60": [], "60-70": [], "70-80": [], "80+": []}
    for t in trades:
        post = t.get("conviction_posterior", 0)
        if isinstance(post, (int, float)):
            post *= 100
        outcome = t.get("outcome", "")
        if outcome not in ("WIN", "LOSS"): continue
        if 40 <= post < 50: conv_groups["40-50"].append(t)
        elif 50 <= post < 60: conv_groups["50-60"].append(t)
        elif 60 <= post < 70: conv_groups["60-70"].append(t)
        elif 70 <= post < 80: conv_groups["70-80"].append(t)
        elif post >= 80: conv_groups["80+"].append(t)

    for group, gt in conv_groups.items():
        if len(gt) >= 30:
            wins = sum(1 for t in gt if t["outcome"] == "WIN")
            tables["conviction_calibration"][group] = {
                "actual_wr": round(wins/len(gt), 4), "n_trades": len(gt),
            }

    return tables


# ═══════════════════════════════════════════════════════════════════════════════
# FORWARD MONTE CARLO
# ═══════════════════════════════════════════════════════════════════════════════

def forward_simulation(trades, n_sims=1000):
    if not trades:
        return {"error": "No data"}

    completed = [t for t in trades if t.get("outcome") in ("WIN", "LOSS")]
    if len(completed) < 50:
        return {"error": f"Only {len(completed)} completed trades"}

    daily_results = []
    for _ in range(n_sims):
        daily_pnl = 0.0
        n_trades = random.randint(15, 30)
        for _ in range(n_trades):
            trade = random.choice(completed)
            r = trade.get("r_multiple", 0)
            daily_pnl += r * 20
        daily_results.append(daily_pnl)

    daily_results.sort()
    n = len(daily_results)
    return {
        "median_pnl": round(daily_results[n // 2], 2),
        "p5_pnl": round(daily_results[int(n * 0.05)], 2),
        "p95_pnl": round(daily_results[int(n * 0.95)], 2),
        "prob_profitable": round(sum(1 for d in daily_results if d > 0) / n, 4),
        "prob_daily_limit": round(sum(1 for d in daily_results if d < -2500) / n, 4),
        "deployment_recommendation": "DEPLOY FULL SIZE" if daily_results[n // 2] > 0 else "REDUCE SIZE",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# EDGE SIGNIFICANCE
# ═══════════════════════════════════════════════════════════════════════════════

def is_edge_significant(wins, total, null_wr=0.50):
    if total < 30: return False, 0, 1.0
    observed = wins / total
    z = (observed - null_wr) / math.sqrt(null_wr * (1 - null_wr) / total)
    p = 0.5 * (1 - math.erf(z / math.sqrt(2)))
    return p < 0.05, observed, p


# ═══════════════════════════════════════════════════════════════════════════════
# NIGHTLY PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def run_nightly():
    logger.info("═══ GENESIS NIGHTLY PIPELINE ═══")

    ghost_trades = load_ghost_trades(30)
    evidence = load_evidence(30)
    all_trades = ghost_trades + evidence

    if len(all_trades) < 100:
        msg = f"[GENESIS] Only {len(all_trades)} trades — skipping calibration"
        logger.warning(msg)
        send_telegram(f"🧬 {msg}")
        return

    tables = build_probability_tables(all_trades)
    forward = forward_simulation(all_trades)

    # Identify disabled setups (max 3)
    disabled = []
    for sid, data in tables.get("priors", {}).items():
        if data["n_trades"] >= 50 and data["base_wr"] < 0.35:
            disabled.append(sid)
    disabled = disabled[:3]

    # Significance testing
    significant_setups = []
    for sid, data in tables.get("priors", {}).items():
        wins = int(data["base_wr"] * data["n_trades"])
        sig, wr, p = is_edge_significant(wins, data["n_trades"])
        if sig:
            significant_setups.append(f"{sid}: WR={wr:.1%} p={p:.4f}")

    calibration = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ghost_trades_processed": len(ghost_trades),
        "evidence_records_processed": len(evidence),
        "total_trades": len(all_trades),
        "priors": tables["priors"],
        "regime_multipliers": tables["regime_multipliers"],
        "session_multipliers": tables["session_multipliers"],
        "time_multipliers": tables["time_multipliers"],
        "conviction_calibration": tables["conviction_calibration"],
        "forward_sim": forward,
        "disabled_setups": disabled,
        "significant_setups": significant_setups,
        "deployment_recommendation": forward.get("deployment_recommendation", "HOLD"),
    }

    # Write calibration file
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    cal_path = CAL_DIR / "forge_calibration.json"
    with open(cal_path, "w") as f:
        json.dump(calibration, f, indent=2, default=str)
    logger.info("[GENESIS] Calibration written: %s", cal_path)

    # Telegram report
    n_priors = len(tables["priors"])
    n_regime = sum(len(v) for v in tables["regime_multipliers"].values())
    n_session = sum(len(v) for v in tables["session_multipliers"].values())
    conv_cal = tables.get("conviction_calibration", {})

    report_lines = [
        f"🧬 <b>GENESIS NIGHTLY — {date.today()}</b>",
        f"",
        f"📊 Data: {len(ghost_trades)} ghost + {len(evidence)} evidence = {len(all_trades)} trades",
        f"🎯 Setups calibrated: {n_priors}",
        f"📈 Regime multipliers: {n_regime}",
        f"⏰ Session multipliers: {n_session}",
        f"",
    ]

    if conv_cal:
        report_lines.append(f"<b>CONVICTION CALIBRATION:</b>")
        for group, data in sorted(conv_cal.items()):
            report_lines.append(f"  {group}%: actual WR = {data['actual_wr']:.1%} ({data['n_trades']} trades)")

    report_lines.append(f"")
    report_lines.append(f"<b>TOP SETUPS:</b>")
    for sid, data in sorted(tables["priors"].items(), key=lambda x: x[1]["base_wr"], reverse=True)[:5]:
        report_lines.append(f"  {sid}: {data['base_wr']:.1%} WR ({data['n_trades']} trades)")

    if disabled:
        report_lines.append(f"")
        report_lines.append(f"⛔ DISABLED: {', '.join(disabled)}")

    report_lines.append(f"")
    report_lines.append(f"<b>FORWARD SIM:</b>")
    report_lines.append(f"  Median: ${forward.get('median_pnl', 0):.0f}/day")
    report_lines.append(f"  5th %ile: ${forward.get('p5_pnl', 0):.0f}")
    report_lines.append(f"  95th %ile: ${forward.get('p95_pnl', 0):.0f}")
    report_lines.append(f"  P(profitable): {forward.get('prob_profitable', 0):.0%}")
    report_lines.append(f"  Recommendation: {forward.get('deployment_recommendation', 'HOLD')}")

    if significant_setups:
        report_lines.append(f"")
        report_lines.append(f"<b>SIGNIFICANT EDGE (p&lt;0.05):</b>")
        for s in significant_setups[:5]:
            report_lines.append(f"  {s}")

    send_telegram("\n".join(report_lines))
    logger.info("[GENESIS] Nightly complete. %d setups calibrated.", n_priors)


# ═══════════════════════════════════════════════════════════════════════════════
# SCHEDULER — sleep until 00:05 ET, run pipeline, repeat
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    logger.info("╔══════════════════════════════════════════════════════════════╗")
    logger.info("║  NEXUS CAPITAL — GENESIS NIGHTLY CALIBRATION ENGINE          ║")
    logger.info("║  Runs at 00:05 ET | Reads Ghost + Evidence | Writes Cal      ║")
    logger.info("╚══════════════════════════════════════════════════════════════╝")

    # Ensure directories exist
    for d in [GHOST_DIR, EVIDENCE_DIR, CAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    send_telegram("🧬 <b>GENESIS NIGHTLY ENGINE ONLINE</b>\nCalibration runs at 00:05 ET daily")

    while True:
        now = now_et()
        # Calculate seconds until 00:05 ET
        target = now.replace(hour=0, minute=5, second=0, microsecond=0)
        if now.hour >= 0 and now.minute >= 5:
            target += timedelta(days=1)
        wait_seconds = (target - now).total_seconds()

        logger.info("[GENESIS] Next run at 00:05 ET (%d minutes)", wait_seconds / 60)
        time.sleep(max(60, wait_seconds))

        try:
            run_nightly()
        except Exception as e:
            logger.error("[GENESIS] Pipeline failed: %s", e, exc_info=True)
            send_telegram(f"🚨 <b>GENESIS FAILED</b>\n{str(e)[:200]}")

        # Sleep at least 23 hours before checking again
        time.sleep(82800)


if __name__ == "__main__":
    main()
