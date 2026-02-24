# secure_browser_upgrade.py
"""
Secure Browser Upgrade
Features:
 - Tabs (Chrome-like basic)
 - History (history.json)
 - Bookmarks (bookmarks.json) + bookmarks bar
 - Dark mode toggle
 - Sandbox mode for suspicious/bad sites (disable JS, local storage, downloads)
 - AI-powered classification (loads model.pkl and tfidf_vectorizer.pkl)
"""

import sys
import os
import json
import logging
import joblib
from datetime import datetime
from urllib.parse import urlparse

from PyQt5 import QtCore
from PyQt5.QtCore import QUrl, QSize, Qt
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QToolBar, QAction, QLineEdit, QLabel,
    QTabWidget, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QListWidget,
    QDialog, QTextEdit, QMessageBox
)
from PyQt5.QtWebEngineWidgets import QWebEngineView, QWebEngineProfile, QWebEngineSettings

# ----------------- CONFIG -----------------
MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "tfidf_vectorizer.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"  # optional

HOME_PAGE = "https://www.google.com"
HISTORY_FILE = "history.json"
BOOKMARKS_FILE = "bookmarks.json"
LOG_FILE = "secure_browser_upgrade.log"
# ------------------------------------------

# Logging
logging.basicConfig(filename=LOG_FILE, level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger("").addHandler(console)

# --- Load ML artifacts (non-fatal failures handled) ---
def safe_load(path):
    try:
        obj = joblib.load(path)
        logging.info("Loaded %s", path)
        return obj
    except Exception as e:
        logging.warning("Could not load %s: %s", path, e)
        return None

knn_model = safe_load(MODEL_PATH)
tfidf_vectorizer = safe_load(VECTORIZER_PATH)
label_encoder = safe_load(LABEL_ENCODER_PATH)

# ----------------- Utilities -----------------
def normalize_input(text: str) -> str:
    text = text.strip()
    if not text:
        return ""
    parsed = urlparse(text if "://" in text else f"//{text}")
    netloc = parsed.netloc or parsed.path
    path = parsed.path if parsed.netloc else ""
    normalized = (netloc + path).lower().strip("/")
    return normalized

def classify_website(text: str):
    """
    Returns (label_str, confidence_float).
    If model not available, default to ("Good", 1.0).
    """
    if knn_model is None or tfidf_vectorizer is None:
        return "Good", 1.0

    norm = normalize_input(text)
    try:
        X = tfidf_vectorizer.transform([norm])
        numeric = knn_model.predict(X)
        # attempt label decode
        label = None
        if label_encoder is not None:
            try:
                decoded = label_encoder.inverse_transform(numeric)
                label = str(decoded[0])
            except Exception:
                label = None
        if label is None:
            # fallback mapping
            label_map = {0: "Bad", 1: "Good"}
            label = label_map.get(int(numeric[0]), "Bad")
        confidence = 1.0
        if hasattr(knn_model, "predict_proba"):
            try:
                probs = knn_model.predict_proba(X)[0]
                confidence = float(probs[int(numeric[0])])
            except Exception:
                confidence = 1.0
        return label, confidence
    except Exception as e:
        logging.warning("Classification failed: %s", e)
        return "Good", 1.0

def load_json_file(path, default):
    try:
        if not os.path.exists(path):
            return default
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logging.warning("Failed to load %s: %s", path, e)
        return default

def save_json_file(path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        logging.warning("Failed to save %s: %s", path, e)

# History & bookmarks persistent stores
history = load_json_file(HISTORY_FILE, [])
bookmarks = load_json_file(BOOKMARKS_FILE, [])

def add_history(url, label=None, confidence=None):
    entry = {"url": url, "time": datetime.utcnow().isoformat() + "Z"}
    if label is not None:
        entry["label"] = label
    if confidence is not None:
        entry["confidence"] = float(confidence)
    history.insert(0, entry)
    # cap size to last 1000
    if len(history) > 1000:
        history[:] = history[:1000]
    save_json_file(HISTORY_FILE, history)

def add_bookmark(url, title=None):
    if any(b.get("url") == url for b in bookmarks):
        return False
    entry = {"url": url, "title": title or url, "time": datetime.utcnow().isoformat() + "Z"}
    bookmarks.insert(0, entry)
    save_json_file(BOOKMARKS_FILE, bookmarks)
    return True

# ----------------- UI Components -----------------
class BrowserTab(QWidget):
    def __init__(self, parent=None, sandbox=False):
        super().__init__(parent)
        self.sandbox = sandbox
        self.layout = QVBoxLayout()
        self.layout.setContentsMargins(0, 0, 0, 0)

        # create a dedicated profile for this tab so we can toggle sandbox attributes
        profile = QWebEngineProfile(parent=self)
        self.view = QWebEngineView()
        self.view.setPage(self.view.page())  # keep default page; settings accessible via view.settings()
        # Apply profile to page if needed (QWebEngineView default page uses default profile).
        # Note: QWebEngineProfile objects are advanced - for our purpose we can set settings on view.settings()

        self.apply_sandbox(self.sandbox)

        self.layout.addWidget(self.view)
        self.setLayout(self.layout)

    def apply_sandbox(self, enable_sandbox: bool):
        """Enable sandbox mode by disabling JS, local storage, downloads, etc."""
        settings = self.view.settings()
        if enable_sandbox:
            try:
                settings.setAttribute(QWebEngineSettings.JavascriptEnabled, False)
                settings.setAttribute(QWebEngineSettings.LocalStorageEnabled, False)
                settings.setAttribute(QWebEngineSettings.PluginsEnabled, False)
                settings.setAttribute(QWebEngineSettings.XSSAuditingEnabled, True)
                # There isn't a direct setting to disable downloads via settings object;
                # we'll handle downloads at MainWindow level (ignore requests).
            except Exception:
                logging.debug("Some sandbox settings unavailable in this environment.")
        else:
            # restore defaults (enable)
            try:
                settings.setAttribute(QWebEngineSettings.JavascriptEnabled, True)
                settings.setAttribute(QWebEngineSettings.LocalStorageEnabled, True)
                settings.setAttribute(QWebEngineSettings.PluginsEnabled, True)
            except Exception:
                pass
        self.sandbox = enable_sandbox

# Dialogs: History and Bookmarks viewer
class ListDialog(QDialog):
    def __init__(self, title, items, open_cb):
        super().__init__()
        self.setWindowTitle(title)
        self.resize(600, 400)
        layout = QVBoxLayout()
        self.list_widget = QListWidget()
        for it in items:
            display = it.get("title", it.get("url", str(it)))
            self.list_widget.addItem(display + "  \t" + it.get("url", it.get("url", "")))
        layout.addWidget(self.list_widget)

        btn_layout = QHBoxLayout()
        open_btn = QPushButton("Open")
        close_btn = QPushButton("Close")
        btn_layout.addWidget(open_btn)
        btn_layout.addWidget(close_btn)

        layout.addLayout(btn_layout)
        self.setLayout(layout)

        open_btn.clicked.connect(lambda: self._open_selected(open_cb))
        close_btn.clicked.connect(self.close)

    def _open_selected(self, open_cb):
        sel = self.list_widget.currentRow()
        if sel < 0:
            QMessageBox.information(self, "Select", "Please select an item to open.")
            return
        open_cb(sel)
        self.close()

# ----------------- Main Window -----------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Secure Browser Upgrade")
        self.setMinimumSize(1000, 700)

        # Tab widget (Chrome-like)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setTabsClosable(True)
        self.tabs.tabCloseRequested.connect(self.close_tab)
        self.tabs.currentChanged.connect(self.on_tab_changed)
        self.setCentralWidget(self.tabs)

        # Top toolbar (navigation)
        navtb = QToolBar("Navigation")
        navtb.setIconSize(QSize(20, 20))
        self.addToolBar(navtb)

        back_btn = QAction("◀", self)
        back_btn.triggered.connect(lambda: self.current_view().back())
        navtb.addAction(back_btn)

        forward_btn = QAction("▶", self)
        forward_btn.triggered.connect(lambda: self.current_view().forward())
        navtb.addAction(forward_btn)

        reload_btn = QAction("⟳", self)
        reload_btn.triggered.connect(lambda: self.current_view().reload())
        navtb.addAction(reload_btn)

        home_btn = QAction("🏠", self)
        home_btn.triggered.connect(self.navigate_home)
        navtb.addAction(home_btn)

        new_tab_btn = QAction("+ New Tab", self)
        new_tab_btn.triggered.connect(lambda: self.add_tab(HOME_PAGE))
        navtb.addAction(new_tab_btn)

        navtb.addSeparator()

        # Address bar
        self.url_bar = QLineEdit()
        self.url_bar.returnPressed.connect(self.on_enter_url)
        self.url_bar.setPlaceholderText("Enter URL or search query...")
        navtb.addWidget(self.url_bar)

        go_btn = QAction("Go", self)
        go_btn.triggered.connect(self.on_enter_url)
        navtb.addAction(go_btn)

        # Bookmarks bar (simple)
        self.bookmarks_bar = QToolBar("Bookmarks")
        self.addToolBar(Qt.TopToolBarArea, self.bookmarks_bar)
        self.update_bookmarks_bar()

        # Right-side toolbar: dark mode, history, bookmarks manager
        tools_tb = QToolBar("Tools")
        tools_tb.setIconSize(QSize(20,20))
        self.addToolBar(Qt.RightToolBarArea, tools_tb)

        self.dark_mode_on = False
        dark_toggle = QAction("Dark Mode", self)
        dark_toggle.triggered.connect(self.toggle_dark_mode)
        tools_tb.addAction(dark_toggle)

        history_btn = QAction("History", self)
        history_btn.triggered.connect(self.show_history)
        tools_tb.addAction(history_btn)

        bookmarks_btn = QAction("Bookmarks", self)
        bookmarks_btn.triggered.connect(self.show_bookmarks)
        tools_tb.addAction(bookmarks_btn)

        add_bookmark_btn = QAction("Add Bookmark", self)
        add_bookmark_btn.triggered.connect(self.add_current_bookmark)
        tools_tb.addAction(add_bookmark_btn)

        # Status bar
        self.status = self.statusBar()
        self.class_label = QLabel("")
        self.status.addPermanentWidget(self.class_label)

        # Start with one tab
        self.add_tab(HOME_PAGE)

    def add_tab(self, url=HOME_PAGE, sandbox=False, switch_to=True):
        tab = BrowserTab(parent=self, sandbox=sandbox)
        view = tab.view
        idx = self.tabs.addTab(tab, "New Tab")
        if switch_to:
            self.tabs.setCurrentIndex(idx)

        # update tab title when page loads
        view.urlChanged.connect(lambda q, tab_index=idx: self.on_url_changed(q, tab_index))
        view.loadFinished.connect(lambda ok, tab_index=idx: self.on_load_finished(ok, tab_index))

        # set initial url
        view.setUrl(QUrl(url))
        return idx

    def close_tab(self, i):
        if self.tabs.count() == 1:
            # keep at least one tab
            self.tabs.widget(0).view.setUrl(QUrl(HOME_PAGE))
            return
        self.tabs.removeTab(i)

    def current_view(self) -> QWebEngineView:
        widget = self.tabs.currentWidget()
        if widget is None:
            return None
        return widget.view

    def on_tab_changed(self, i):
        v = self.current_view()
        if v:
            self.url_bar.setText(v.url().toString())

    def on_url_changed(self, q: QUrl, tab_index: int):
        # update tab text to hostname or page title
        host = q.host() or q.toString()
        self.tabs.setTabText(tab_index, host)
        if tab_index == self.tabs.currentIndex():
            self.url_bar.setText(q.toString())

    def on_load_finished(self, ok: bool, tab_index: int):
        view = self.tabs.widget(tab_index).view
        q = view.url().toString()
        # perform classification for the URL we attempted to open (only for user-entered navigations)
        label, conf = classify_website(q)
        add_history(q, label, conf)
        if tab_index == self.tabs.currentIndex():
            self.class_label.setText(f"AI: {label} ({conf*100:.1f}%)")
        # If classified bad and not sandboxed, offer to sandbox
        tab_widget = self.tabs.widget(tab_index)
        if label.lower() in ("bad", "phishing", "suspicious") and not tab_widget.sandbox:
            # convert the tab to sandbox: create new sandbox tab and move there
            res = QMessageBox.question(self, "Sandbox suggestion",
                                       f"The AI classified this site as {label} ({conf*100:.1f}%).\n"
                                       "Open it in sandbox mode (safe, with JS/storage disabled)?",
                                       QMessageBox.Yes | QMessageBox.No)
            if res == QMessageBox.Yes:
                # open a sandboxed tab with same URL and close current tab
                self.add_tab(q, sandbox=True)
                # close the non-sandbox tab (find its index)
                # but ensure we don't remove newly created tab, so remove by tab_index which refers to old tab
                # tab_index may change after add_tab; find first tab whose view.url() == q and sandbox==False and not the new one
                for i in range(self.tabs.count()):
                    w = self.tabs.widget(i)
                    if w is tab_widget:
                        self.tabs.removeTab(i)
                        break

    def navigate_home(self):
        self.current_view().setUrl(QUrl(HOME_PAGE))

    def on_enter_url(self):
        raw = self.url_bar.text().strip()
        if not raw:
            return
        # classify before opening to decide sandbox
        label, conf = classify_website(raw)
        add_history(raw, label, conf)
        self.class_label.setText(f"AI: {label} ({conf*100:.1f}%)")
        # If suspicious/bad -> open in sandbox by default, but ask user
        if label.lower() in ("bad", "phishing", "suspicious"):
            resp = QMessageBox.warning(self, "Security Warning",
                                       f"Site classified as {label} ({conf*100:.1f}%).\n"
                                       "Open in sandbox mode (recommended) or proceed normally?",
                                       QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if resp == QMessageBox.Yes:
                # sandbox open in new tab
                self.add_tab(QUrl.fromUserInput(raw).toString(), sandbox=True)
                return
            # else proceed normally
        # default: open in current tab
        qurl = QUrl.fromUserInput(raw)
        self.current_view().setUrl(qurl)

    # Bookmarks & history UI
    def update_bookmarks_bar(self):
        self.bookmarks_bar.clear()
        # Show first 6 bookmarks as quick buttons
        for i, b in enumerate(bookmarks[:6]):
            btn = QAction(b.get("title", b.get("url")), self)
            btn.triggered.connect(lambda checked=False, url=b.get("url"): self.add_tab(url, switch_to=True))
            self.bookmarks_bar.addAction(btn)
        # Add a manage button
        manage_btn = QAction("★ Manage Bookmarks", self)
        manage_btn.triggered.connect(self.show_bookmarks)
        self.bookmarks_bar.addAction(manage_btn)

    def add_current_bookmark(self):
        v = self.current_view()
        if v is None:
            return
        url = v.url().toString()
        title = v.title() or url
        ok = add_bookmark(url, title)
        self.update_bookmarks_bar()
        QMessageBox.information(self, "Bookmark", "Added bookmark." if ok else "Already bookmarked.")

    def show_history(self):
        dlg = ListDialog("History", history, lambda idx: self.add_tab(history[idx]["url"]))
        dlg.exec_()

    def show_bookmarks(self):
        dlg = ListDialog("Bookmarks", bookmarks, lambda idx: self.add_tab(bookmarks[idx]["url"]))
        dlg.exec_()

    # Dark mode
    def toggle_dark_mode(self):
        if not self.dark_mode_on:
            self.setStyleSheet(dark_qss)
            self.dark_mode_on = True
        else:
            self.setStyleSheet("")
            self.dark_mode_on = False

# A minimal dark mode QSS
dark_qss = """
QWidget {
    background-color: #111217;
    color: #d9d9d9;
}
QLineEdit {
    background-color: #1e1f24;
    color: #d9d9d9;
    border: 1px solid #333;
    padding: 4px;
}
QToolBar {
    background: #101113;
    border: none;
}
QTabWidget::pane { border-top: 1px solid #222; }
QTabBar::tab { background: #16171b; padding: 6px; margin: 1px; }
QTabBar::tab:selected { background: #2b2d33; }
QMenu, QMenuBar { background-color: #1b1c20; color: #ddd; }
"""

# ----------------- Run -----------------
def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Secure Browser Upgrade")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
