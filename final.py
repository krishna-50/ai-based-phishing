# secure_browser.py
import sys
import os
import logging
import joblib
from datetime import datetime
from urllib.parse import urlparse

from PyQt5.QtCore import QUrl, Qt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QToolBar, QAction, QLineEdit,
    QMessageBox, QLabel, QPushButton, QHBoxLayout, QWidget
)
from PyQt5.QtWebEngineWidgets import QWebEngineView

# ---------------------- Configuration ----------------------
MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"

HOME_PAGE = "https://www.google.com"
LOG_FILE = "secure_browser.log"

# Optional hosts blocking (requires admin)
WINDOWS_HOSTS = r"C:\Windows\System32\drivers\etc\hosts"
SITES_TO_BLOCK = ["www.x.com"]  # example placeholder
REDIRECT_IP = "127.0.0.1"
ENABLE_HOSTS_EDIT = False  # set True only if you want to modify hosts file (run as admin)
# -----------------------------------------------------------

# ---------------------- Logging setup ----------------------
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)
# -----------------------------------------------------------

# ---------------------- Load ML artifacts -------------------
try:
    knn_model = joblib.load(MODEL_PATH)
    tfidf_vectorizer = joblib.load(VECTORIZER_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
except Exception as e:
    logging.error("Failed to load ML artifacts: %s", e)
    raise SystemExit("Ensure model, vectorizer, and label encoder files exist and paths are correct.")
# -----------------------------------------------------------

# ---------------------- Helper functions --------------------
def normalize_input(text: str) -> str:
    """Normalize the user input so the model sees a consistent string."""
    text = text.strip()
    # If it's a full URL, keep the netloc + path; if plain domain like example.com, keep as-is
    parsed = urlparse(text if "://" in text else f"//{text}")
    netloc = parsed.netloc or parsed.path  # parsed.path contains domain when //domain passed
    path = parsed.path if parsed.netloc else ""  # avoid duplicating domain in path
    normalized = (netloc + path).lower().strip("/")
    return normalized

def classify_website(text: str):
    """
    Returns (label_str, confidence_float).
    Confidence is model probability for predicted class if available, else 1.0.
    """
    norm = normalize_input(text)
    X = tfidf_vectorizer.transform([norm])
    numeric_pred = knn_model.predict(X)
    label_map = {0: "Bad", 1: "Good"}  # adjust if your labels are different
    label = label_map.get(int(numeric_pred[0]), "Bad")

    # Get confidence if model supports predict_proba
    confidence = None
    if hasattr(knn_model, "predict_proba"):
        try:
            probs = knn_model.predict_proba(X)[0]
            # probability for the predicted class
            confidence = float(probs[int(numeric_pred[0])])
        except Exception:
            confidence = None

    if confidence is None:
        confidence = 1.0  # fallback

    # also decode label_encoder class if you want the original names
    return label, confidence, norm

def log_event(event_type: str, url: str, label: str, confidence: float, notes: str = ""):
    logging.info("%s | url=%s | label=%s | confidence=%.3f %s",
                 event_type, url, label, confidence, f"| notes={notes}" if notes else "")

# Optionally edit hosts file (disabled by default)
def keep_hosts_clean():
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
    if not ENABLE_HOSTS_EDIT:
        return False, "Hosts editing is disabled in config."
    try:
        with open(WINDOWS_HOSTS, "r+") as hostfile:
            content = hostfile.read()
            if site in content:
                return False, "Site already present in hosts."
            hostfile.write(f"{REDIRECT_IP} {site}\n")
        return True, "Blocked via hosts file."
    except PermissionError:
        return False, "Permission denied. Run as admin to modify hosts."
    except Exception as e:
        return False, str(e)
# -----------------------------------------------------------

# ---------------------- Main Window ------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Secure Browser")
        self.setMinimumSize(900, 600)

        # Web view
        self.browser = QWebEngineView()
        self.browser.setUrl(QUrl(HOME_PAGE))
        self.setCentralWidget(self.browser)

        # Toolbar
        navbar = QToolBar("Navigation")
        navbar.setIconSize(self.style().standardIcon(QMessageBox.Information).actualSize(self.size()))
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

        # Status bar with label for classification
        self.status = self.statusBar()
        self.class_label = QLabel("")
        self.status.addPermanentWidget(self.class_label)

        # Keep URL in sync
        self.browser.urlChanged.connect(self.update_url_bar)

    def navigate_home(self):
        self.browser.setUrl(QUrl(HOME_PAGE))

    def update_url_bar(self, q: QUrl):
        self.url_bar.setText(q.toString())

    def on_enter_url(self):
        raw = self.url_bar.text().strip()
        if not raw:
            return

        label, conf, normalized = classify_website(raw)
        # show small status label
        self.class_label.setText(f"AI: {label} ({conf*100:.1f}%)")
        log_event("CLASSIFY", normalized, label, conf)

        if label == "Good":
            qurl = QUrl.fromUserInput(raw)
            self.browser.setUrl(qurl)
            return

        # label == Bad -> show popup with options
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Warning)
        msg.setWindowTitle("Security Warning")
        msg.setText(f"The site appears DANGEROUS: '{raw}'")
        msg.setInformativeText(
            f"AI classification: {label} ({conf*100:.1f}% confidence).\n\n"
            "Do you want to proceed, cancel, or report this site?"
        )
        # Add buttons: Proceed, Cancel, Report
        proceed_btn = msg.addButton("Proceed", QMessageBox.AcceptRole)
        cancel_btn = msg.addButton("Cancel", QMessageBox.RejectRole)
        report_btn = msg.addButton("Report", QMessageBox.ActionRole)
        msg.setDefaultButton(cancel_btn)

        msg.exec_()
        chosen = msg.clickedButton()

        if chosen == proceed_btn:
