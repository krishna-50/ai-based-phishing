"""
secure_browser_full.py

Requirements:
    pip install PyQt5 PyQtWebEngine joblib

Usage:
    python secure_browser_full.py

Notes:
- If you enable hosts editing (ENABLE_HOSTS_EDIT = True) you MUST run as Administrator on Windows.
- Adjust MODEL_PATH, VECTORIZER_PATH, LABEL_ENCODER_PATH if your artifact filenames/paths differ.
"""

import sys
import os
import logging
import joblib
from datetime import datetime
from urllib.parse import urlparse

from PyQt5 import QtCore
from PyQt5.QtCore import QUrl, QSize, Qt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QToolBar, QAction, QLineEdit,
    QMessageBox, QLabel
)
from PyQt5.QtWebEngineWidgets import QWebEngineView

# ------------------ Configuration ------------------
MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"

HOME_PAGE = "https://www.google.com"
LOG_FILE = "secure_browser.log"
REPORTS_FILE = "reported_sites.txt"

# Optional hosts blocking (requires admin)
WINDOWS_HOSTS = r"C:\Windows\System32\drivers\etc\hosts"
SITES_TO_BLOCK = []  # fill with domains e.g. ["bad.example.com"]
REDIRECT_IP = "127.0.0.1"
ENABLE_HOSTS_EDIT = False  # set True only if you want to modify hosts file (and run as admin)
# ---------------------------------------------------

# ------------------ Logging ------------------------
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)
# ---------------------------------------------------

# ------------------ Load ML artifacts ----------------
def safe_load(path, name):
    try:
        obj = joblib.load(path)
        logging.info("Loaded %s from %s", name, path)
        return obj
    except Exception as e:
        logging.error("Failed to load %s from %s: %s", name, path, e)
        return None

knn_model = safe_load(MODEL_PATH, "model")
tfidf_vectorizer = safe_load(VECTORIZER_PATH, "tfidf vectorizer")
label_encoder = safe_load(LABEL_ENCODER_PATH, "label encoder")

if knn_model is None or tfidf_vectorizer is None:
    raise SystemExit("Model or vectorizer missing. Fix paths and try again.")
# label_encoder can be optional (we handle mapping without it)
# -------------------------------------------------------

# ------------------ Helper functions -----------------
def normalize_input(text: str) -> str:
    """Normalize input so model sees the domain+path consistently."""
    text = text.strip()
    if not text:
        return ""
    # Ensure parsing works for inputs like example.com
    parsed = urlparse(text if "://" in text else f"//{text}")
    netloc = parsed.netloc or parsed.path
    path = parsed.path if parsed.netloc else ""
    normalized = (netloc + path).lower().strip("/")
    return normalized

def numeric_to_label(numeric_pred):
    """
    Convert numeric prediction to human label.
    Priority:
      1) Use label_encoder.inverse_transform if label_encoder is available
      2) Else use default mapping {0: "Bad", 1: "Good"}
    """
    try:
        if label_encoder is not None:
            # label_encoder expects array-like of integers
            decoded = label_encoder.inverse_transform(numeric_pred)
            return str(decoded[0])
    except Exception:
        logging.debug("Label encoder inverse_transform failed; falling back to default mapping.")
    # fallback mapping
    fallback = {0: "Bad", 1: "Good"}
    return fallback.get(int(numeric_pred[0]), "Bad")

def classify_website(text: str):
    """
    Returns (label_str, confidence_float, normalized_text).
    Confidence from predict_proba if available, else 1.0.
    """
    normalized = normalize_input(text)
    X = tfidf_vectorizer.transform([normalized])
    numeric_pred = knn_model.predict(X)
    label = numeric_to_label(numeric_pred)

    confidence = 1.0
    if hasattr(knn_model, "predict_proba"):
        try:
            probs = knn_model.predict_proba(X)[0]
            confidence = float(probs[int(numeric_pred[0])])
        except Exception:
            confidence = 1.0

    return label, confidence, normalized

def log_event(event_type: str, url: str, label: str, confidence: float, notes: str = ""):
    logging.info("%s | url=%s | label=%s | confidence=%.3f %s", event_type, url, label, confidence, f"| notes={notes}" if notes else "")

def keep_hosts_clean():
    """Keep hosts file entries but remove entries from SITES_TO_BLOCK (if present)."""
    if not ENABLE_HOSTS_EDIT:
        return
    try:
        with open(WINDOWS_HOSTS, "r+") as hostfile:
            hosts = hostfile.readlines()
            hostfile.seek(0)
            for host in hosts:
                if not any(site in host for site in SITES_TO_BLOCK):
                    hostfile.write(host)
            hostfile.truncate()
        logging.info("Cleaned hosts file (kept existing entries but removed blocked sites).")
    except PermissionError:
        logging.warning("Permission denied while editing hosts file; run as admin to enable hosts editing.")
    except Exception as e:
        logging.error("Error editing hosts file: %s", e)

def add_site_to_hosts(site: str):
    """Attempt to add site to hosts file. Returns (success_bool, message)."""
    if not ENABLE_HOSTS_EDIT:
        return False, "Hosts editing disabled in config."
    try:
        with open(WINDOWS_HOSTS, "r+") as hostfile:
            content = hostfile.read()
            if site in content:
                return False, "Already present in hosts."
            hostfile.write(f"{REDIRECT_IP} {site}\n")
        return True, "Added to hosts."
    except PermissionError:
        return False, "Permission denied. Run as admin."
    except Exception as e:
        return False, str(e)

def record_report(site: str, label: str, confidence: float, notes: str = ""):
    """Append a user report to REPORTS_FILE."""
    try:
        with open(REPORTS_FILE, "a", encoding="utf-8") as f:
            f.write(f"{datetime.utcnow().isoformat()}Z | {site} | {label} | {confidence:.3f} | {notes}\n")
        logging.info("Recorded report for %s", site)
    except Exception as e:
        logging.error("Failed to write report file: %s", e)
# -------------------------------------------------------

# ------------------ MainWindow ------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Secure Browser (AI-powered)")
        self.setMinimumSize(900, 600)

        # Web view
        self.browser = QWebEngineView()
        self.browser.setUrl(QUrl(HOME_PAGE))
        self.setCentralWidget(self.browser)

        # Navigation toolbar
        navbar = QToolBar("Navigation")
        navbar.setIconSize(QSize(24, 24))
        self.addToolBar(navbar)

        back_btn = QAction("Back", self)
        back_btn.triggered.connect(self.browser.back)
        navbar.addAction(back_btn)

        forward_btn = QAction("Forward", self)
        forward_btn.triggered.connect(self.browser.forward)
        navbar.addAction(forward_btn)

        reload_btn = QAction("Reload", self)
        reload_btn.triggered.connect(self.browser.reload)
        navbar.addAction(reload_btn)

        home_btn = QAction("Home", self)
        home_btn.triggered.connect(self.navigate_home)
        navbar.addAction(home_btn)

        # Address bar
        self.url_bar = QLineEdit()
        self.url_bar.returnPressed.connect(self.on_enter_url)
        navbar.addWidget(self.url_bar)

        # Status bar showing classification
        self.status = self.statusBar()
        self.class_label = QLabel("")
        self.status.addPermanentWidget(self.class_label)

        # Keep URL in sync
        self.browser.urlChanged.connect(self.update_url_bar)

    def navigate_home(self):
        self.browser.setUrl(QUrl(HOME_PAGE))

    def update_url_bar(self, q: QUrl):
        # Prevent editing during updates if needed
        self.url_bar.setText(q.toString())

    def on_enter_url(self):
        raw = self.url_bar.text().strip()
        if not raw:
            return

        label, conf, normalized = classify_website(raw)
        # Show small status label
        try:
            self.class_label.setText(f"AI: {label} ({conf*100:.1f}%)")
        except Exception:
            self.class_label.setText("")

        log_event("CLASSIFY", normalized, label, conf)

        if label.lower() in ("good", "safe", "legitimate", "1"):
            # Good -> navigate
            qurl = QUrl.fromUserInput(raw)
            self.browser.setUrl(qurl)
            return

        # label treated as bad -> show popup with Proceed / Cancel / Report
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Warning)
        msg.setWindowTitle("Security Warning")
        msg.setText(f"The site appears potentially DANGEROUS: '{raw}'")
        msg.setInformativeText(
            f"AI classification: {label} ({conf*100:.1f}% confidence).\n\n"
            "Choose an action:"
        )

        proceed_btn = msg.addButton("Proceed", QMessageBox.AcceptRole)
        cancel_btn = msg.addButton("Cancel", QMessageBox.RejectRole)
        report_btn = msg.addButton("Report", QMessageBox.ActionRole)
        msg.setDefaultButton(cancel_btn)

        msg.exec_()
        chosen = msg.clickedButton()

        if chosen == proceed_btn:
            log_event("PROCEED", normalized, label, conf, notes="User proceeded despite warning")
            qurl = QUrl.fromUserInput(raw)
            self.browser.setUrl(qurl)
            return

        if chosen == cancel_btn:
            log_event("CANCEL", normalized, label, conf, notes="User canceled navigation")
            # navigate to a safe page or stay
            self.browser.setUrl(QUrl(HOME_PAGE))
            return

        if chosen == report_btn:
            # Record report locally and optionally try to add to hosts
            record_report(normalized, label, conf, notes="User reported site via UI")
            added, msg_text = add_site_to_hosts(normalized)
            if added:
                info = f"Site {normalized} added to hosts and will be blocked by OS."
                log_event("REPORT+HOSTS", normalized, label, conf, notes=msg_text)
            else:
                info = f"Report recorded. Hosts edit: {msg_text}"
                log_event("REPORT", normalized, label, conf, notes=msg_text)

            info_box = QMessageBox(self)
            info_box.setIcon(QMessageBox.Information)
            info_box.setWindowTitle("Report")
            info_box.setText(info)
            info_box.exec_()

            # After report navigate to a safe page
            self.browser.setUrl(QUrl(HOME_PAGE))
            return
# -------------------------------------------------------

def main():
    keep_hosts_clean()
    app = QApplication(sys.argv)
    app.setApplicationName("AI POWERED SECURE BROWSER")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
