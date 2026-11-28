
import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowRight,
  BookOpen,
  Camera,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Hand,
  HelpCircle,
  History,
  Home,
  Languages,
  Menu,
  MessageSquare,
  Mic,
  Search,
  Settings,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import "./App.css";

const navigation = [
  { id: "dashboard", label: "Dashboard", icon: Home },
  { id: "sign-to-text", label: "Sign to Text", icon: Camera },
  { id: "text-to-sign", label: "Text to Sign", icon: MessageSquare },
  { id: "dictionary", label: "Sign Dictionary", icon: BookOpen },
  { id: "history", label: "Translation History", icon: History },
  { id: "about", label: "About & Help", icon: HelpCircle },
];

const signs = [
  { word: "YES", meaning: "An affirmative response", category: "Basic" },
  { word: "NO", meaning: "A negative response", category: "Basic" },
  { word: "PLEASE", meaning: "A polite request", category: "Courtesy" },
  { word: "THANK YOU", meaning: "Expressing gratitude", category: "Courtesy" },
  { word: "SORRY", meaning: "Expressing an apology", category: "Courtesy" },
];

function App() {
  const [activePage, setActivePage] = useState("dashboard");
  const [backendStatus, setBackendStatus] = useState("Checking...");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [searchTerm, setSearchTerm] = useState("");
  const [textInput, setTextInput] = useState("");
  const [translation, setTranslation] = useState(null);
  const [historyItems, setHistoryItems] = useState([]);

  useEffect(() => {
    const controller = new AbortController();

    fetch("http://127.0.0.1:8000/health", {
      signal: controller.signal,
    })
      .then((response) => {
        if (!response.ok) {
          throw new Error("Backend request failed");
        }
        return response.json();
      })
      .then((data) => {
        setBackendStatus(
          data.status === "ok" ? "Connected" : "Unavailable"
        );
      })
      .catch((error) => {
        if (error.name !== "AbortError") {
          setBackendStatus("Disconnected");
        }
      });

    return () => controller.abort();
  }, []);

  const currentPage = navigation.find(
    (item) => item.id === activePage
  );

  const filteredSigns = useMemo(() => {
    return signs.filter((sign) =>
      `${sign.word} ${sign.meaning} ${sign.category}`
        .toLowerCase()
        .includes(searchTerm.toLowerCase())
    );
  }, [searchTerm]);

  function navigateTo(page) {
    setActivePage(page);
    setMobileMenuOpen(false);
  }

  function handleTranslation(event) {
    event.preventDefault();

    const cleanedText = textInput.trim();
    if (!cleanedText) return;

    const matchedSigns = cleanedText
      .toUpperCase()
      .split(/[^A-Z]+/)
      .filter(Boolean)
      .map((word) => signs.find((sign) =>
        sign.word.replace(/\s+/g, "") === word
      ))
      .filter(Boolean);

    const result = {
      text: cleanedText,
      matchedSigns,
      date: new Date().toLocaleString(),
    };

    setTranslation(result);
    setHistoryItems((previous) => [result, ...previous]);
  }

  function renderDashboard() {
    return (
      <>
        <section className="welcome-banner">
          <div className="welcome-content">
            <span className="eyebrow">
              <Sparkles size={15} /> YOUR COMMUNICATION SPACE
            </span>
            <h1>Every sign tells a story.</h1>
            <p>
              Breaking communication barriers through American Sign
              Language. Connect, communicate, and understand each other.
            </p>
            <button
              className="primary-button"
              onClick={() => navigateTo("sign-to-text")}
            >
              Start communicating <ArrowRight size={17} />
            </button>
          </div>
          <div className="welcome-art" aria-hidden="true">
            <div className="art-circle">
              <Hand size={104} strokeWidth={1.2} />
            </div>
            <span className="art-spark spark-one">✦</span>
            <span className="art-spark spark-two">✧</span>
            <span className="art-spark spark-three">✦</span>
          </div>
        </section>

        <section className="section-block">
          <div className="section-heading">
            <div>
              <span className="eyebrow">GET STARTED</span>
              <h2>Choose how to communicate</h2>
              <p>Start a translation in either direction.</p>
            </div>
          </div>

          <div className="action-grid">
            <button
              className="action-card"
              onClick={() => navigateTo("sign-to-text")}
            >
              <span className="action-icon burgundy-icon">
                <Camera size={25} />
              </span>
              <span className="action-card-content">
                <strong>Sign to Text</strong>
                <span>
                  Use your camera to recognize ASL signs and convert
                  them into readable text.
                </span>
                <span className="card-link">
                  Explore module <ArrowRight size={15} />
                </span>
              </span>
              <ChevronRight className="card-chevron" size={20} />
            </button>

            <button
              className="action-card"
              onClick={() => navigateTo("text-to-sign")}
            >
              <span className="action-icon gold-icon">
                <MessageSquare size={25} />
              </span>
              <span className="action-card-content">
                <strong>Text to Sign</strong>
                <span>
                  Enter a message and explore its available sign
                  vocabulary.
                </span>
                <span className="card-link">
                  Explore module <ArrowRight size={15} />
                </span>
              </span>
              <ChevronRight className="card-chevron" size={20} />
            </button>
          </div>
        </section>

        <section className="section-block">
          <div className="section-heading">
            <div>
              <span className="eyebrow">YOUR WORKSPACE</span>
              <h2>Explore CTS</h2>
            </div>
          </div>

          <div className="feature-grid">
            <button
              className="feature-card"
              onClick={() => navigateTo("dictionary")}
            >
              <BookOpen size={23} />
              <strong>Sign Dictionary</strong>
              <span>Explore the initial ASL vocabulary.</span>
            </button>
            <button
              className="feature-card"
              onClick={() => navigateTo("history")}
            >
              <History size={23} />
              <strong>Translation History</strong>
              <span>Review translations from this session.</span>
            </button>
            <button
              className="feature-card"
              onClick={() => navigateTo("about")}
            >
              <HelpCircle size={23} />
              <strong>About & Help</strong>
              <span>Learn about the project and its features.</span>
            </button>
          </div>
        </section>

        <section className="status-panel">
          <div className="status-icon">
            <Activity size={21} />
          </div>
          <div className="status-copy">
            <strong>System connection</strong>
            <span>FastAPI backend health check</span>
          </div>
          <span
            className={`status-pill ${
              backendStatus === "Connected" ? "online" : "offline"
            }`}
          >
            <span className="status-dot" />
            {backendStatus}
          </span>
        </section>
      </>
    );
  }

  function renderSignToText() {
    return (
      <section className="module-layout">
        <div className="module-intro">
          <span className="eyebrow">ASL RECOGNITION</span>
          <h1>Sign to Text</h1>
          <p>
            Translate American Sign Language into readable text.
            Your webcam recognition module will be integrated here.
          </p>
        </div>
        <div className="camera-placeholder">
          <div className="camera-placeholder-icon">
            <Camera size={42} />
          </div>
          <h2>Camera workspace</h2>
          <p>
            The live camera and MediaPipe recognition pipeline will
            appear here when the frontend is connected to the
            recognition system.
          </p>
          <span className="coming-soon">
            <Activity size={14} /> Recognition integration pending
          </span>
        </div>
        <div className="output-panel">
          <div>
            <strong>Recognized text</strong>
            <span>Translation output will appear here.</span>
          </div>
          <div className="empty-output">Waiting for sign input...</div>
        </div>
      </section>
    );
  }

  function renderTextToSign() {
    return (
      <section className="module-layout">
        <div className="module-intro">
          <span className="eyebrow">REVERSE TRANSLATION</span>
          <h1>Text to Sign</h1>
          <p>
            Enter a message to explore matching signs from the
            current sample vocabulary.
          </p>
        </div>

        <form className="text-translation-panel" onSubmit={handleTranslation}>
          <label htmlFor="message-input">Your message</label>
          <textarea
            id="message-input"
            value={textInput}
            onChange={(event) => setTextInput(event.target.value)}
            placeholder="For example: YES, PLEASE, THANK YOU..."
            rows={4}
          />
          <div className="form-footer">
            <span>Try: YES, NO, PLEASE, THANK YOU, SORRY</span>
            <button className="primary-button" type="submit">
              Find signs <ArrowRight size={16} />
            </button>
          </div>
        </form>

        {translation && (
          <div className="output-panel">
            <div>
              <strong>Sample vocabulary matches</strong>
              <span>Results for: “{translation.text}”</span>
            </div>
            {translation.matchedSigns.length > 0 ? (
              <div className="matched-signs">
                {translation.matchedSigns.map((sign, index) => (
                  <div className="matched-sign" key={`${sign.word}-${index}`}>
                    <span className="sign-letter">{sign.word}</span>
                    <span>{sign.meaning}</span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="empty-output">
                No exact vocabulary matches found. This is a sample
                lookup, not a complete sentence translation.
              </p>
            )}
            <p className="notice-text">
              3D sign animation and full sentence translation are
              planned for a later integration stage.
            </p>
          </div>
        )}
      </section>
    );
  }

  function renderDictionary() {
    return (
      <section className="module-layout">
        <div className="module-intro">
          <span className="eyebrow">LEARN ASL</span>
          <h1>Sign Dictionary</h1>
          <p>
            Browse the initial vocabulary selected for Connect Through
            Signs.
          </p>
        </div>

        <div className="search-box">
          <Search size={19} />
          <input
            type="search"
            placeholder="Search signs or meanings..."
            value={searchTerm}
            onChange={(event) => setSearchTerm(event.target.value)}
          />
        </div>

        <div className="dictionary-grid">
          {filteredSigns.map((sign) => (
            <article className="dictionary-card" key={sign.word}>
              <div className="dictionary-symbol">
                <Hand size={32} />
              </div>
              <span className="dictionary-category">{sign.category}</span>
              <h3>{sign.word}</h3>
              <p>{sign.meaning}</p>
              <span className="notice-text">
                Sign demonstration will be added later.
              </span>
            </article>
          ))}
          {filteredSigns.length === 0 && (
            <p className="empty-output">No matching signs found.</p>
          )}
        </div>
      </section>
    );
  }

  function renderHistory() {
    return (
      <section className="module-layout">
        <div className="module-intro">
          <span className="eyebrow">YOUR ACTIVITY</span>
          <h1>Translation History</h1>
          <p>Review translations made during this browser session.</p>
        </div>
        {historyItems.length === 0 ? (
          <div className="empty-state">
            <History size={38} />
            <h2>No translations yet</h2>
            <p>
              Your sample text-to-sign lookups will appear here.
            </p>
            <button
              className="secondary-button"
              onClick={() => navigateTo("text-to-sign")}
            >
              Try a translation <ArrowRight size={16} />
            </button>
          </div>
        ) : (
          <div className="history-list">
            {historyItems.map((item, index) => (
              <article className="history-item" key={`${item.date}-${index}`}>
                <div className="history-icon">
                  <Languages size={20} />
                </div>
                <div>
                  <strong>{item.text}</strong>
                  <span>{item.date}</span>
                </div>
                <CheckCircle2 size={19} className="history-check" />
              </article>
            ))}
          </div>
        )}
      </section>
    );
  }

  function renderAbout() {
    return (
      <section className="module-layout">
        <div className="module-intro">
          <span className="eyebrow">ABOUT THE PROJECT</span>
          <h1>About Connect Through Signs</h1>
          <p>
            A two-way communication platform designed to help
            signing and non-signing people communicate more easily.
          </p>
        </div>
        <div className="about-card">
          <div className="about-icon"><Hand size={30} /></div>
          <h2>Our mission</h2>
          <p>
            Connect Through Signs aims to reduce communication
            barriers by using sign recognition and sign-based
            translation technology.
          </p>
        </div>
        <div className="about-grid">
          <div className="about-card">
            <Camera size={23} />
            <h3>Sign recognition</h3>
            <p>Camera-based hand, face, and upper-body landmark analysis.</p>
          </div>
          <div className="about-card">
            <Languages size={23} />
            <h3>Two-way communication</h3>
            <p>Sign-to-text and text-to-sign translation workflows.</p>
          </div>
          <div className="about-card">
            <ShieldCheck size={23} />
            <h3>Accessibility</h3>
            <p>A clear and approachable interface for communication.</p>
          </div>
        </div>
        <div className="technology-note">
          <strong>Technology stack</strong>
          <p>React · FastAPI · Python · MediaPipe · Machine Learning</p>
        </div>
      </section>
    );
  }

  function renderPage() {
    switch (activePage) {
      case "sign-to-text":
        return renderSignToText();
      case "text-to-sign":
        return renderTextToSign();
      case "dictionary":
        return renderDictionary();
      case "history":
        return renderHistory();
      case "about":
        return renderAbout();
      default:
        return renderDashboard();
    }
  }

  const PageIcon = currentPage?.icon || Home;

  return (
    <div className="app-shell">
      {mobileMenuOpen && (
        <button
          className="mobile-overlay"
          aria-label="Close navigation"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      <aside className={`sidebar ${mobileMenuOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Hand size={25} /></div>
          <div className="brand-name">
            <strong>CONNECT</strong>
            <strong>THROUGH SIGNS</strong>
            <span>COMMUNICATION FOR ALL</span>
          </div>
          <button
            className="close-sidebar"
            aria-label="Close menu"
            onClick={() => setMobileMenuOpen(false)}
          >
            <X size={19} />
          </button>
        </div>

        <div className="sidebar-label">WORKSPACE</div>
        <nav className="sidebar-nav">
          {navigation.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                className={`nav-item ${
                  activePage === item.id ? "nav-active" : ""
                }`}
                onClick={() => navigateTo(item.id)}
              >
                <Icon size={19} />
                <span>{item.label}</span>
                {activePage === item.id && <span className="active-mark" />}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-help">
            <div className="help-symbol"><Sparkles size={18} /></div>
            <strong>Communication matters.</strong>
            <p>Every person deserves to be understood.</p>
          </div>
          <div className="sidebar-version">
            <span className="version-dot" /> CTS · Development Preview
          </div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <button
            className="menu-button"
            aria-label="Open navigation"
            onClick={() => setMobileMenuOpen(true)}
          >
            <Menu size={22} />
          </button>
          <div className="breadcrumb">
            <span>CTS</span>
            <ChevronRight size={15} />
            <strong>{currentPage?.label || "Dashboard"}</strong>
          </div>
          <div className="topbar-right">
            <div className={`connection-indicator ${
              backendStatus === "Connected" ? "connected" : ""
            }`}>
              <span className="status-dot" />
              <span>Backend {backendStatus}</span>
            </div>
            <div className="profile-avatar">C</div>
          </div>
        </header>

        <main className="page-content">
          <div className="mobile-page-title">
            <PageIcon size={20} />
            <span>{currentPage?.label || "Dashboard"}</span>
          </div>
          {renderPage()}
        </main>

        <footer className="app-footer">
          <span>© 2026 Connect Through Signs</span>
          <span>Designed for communication without barriers.</span>
        </footer>
      </div>
    </div>
  );
}

export default App;
