
import { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowRight,
  ArrowLeft,
  BookOpen,
  Camera,
  ChevronRight,
  Hand,
  HelpCircle,
  History,
  Home,
  Languages,
  Menu,
  MessageSquare,
  Mic,
  Search,
  ShieldCheck,
  Sparkles,
  Volume2,
  Square,
  X,
} from "lucide-react";
import Cori from "./components/Cori";
import CoriDashboard from "./components/CoriDashboard";
import "./App.css";


const API_URL = "http://127.0.0.1:8000";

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
  // Open a dictionary detail page automatically when a word is
  // received through the URL query parameter.

  const signFromUrl = new URLSearchParams(window.location.search).get("sign");

  // Stores previously visited application sections.
  const pageHistoryRef = useRef([]);

  const initialSign = signs.find(
    (sign) => sign.word === signFromUrl
  ) || null;

  const [activePage, setActivePage] = useState(
    initialSign ? "dictionary" : "dashboard"
  );

  const [backendStatus, setBackendStatus] = useState("Checking...");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [searchTerm, setSearchTerm] = useState("");
  const [selectedSign, setSelectedSign] = useState(initialSign);

  const [textInput, setTextInput] = useState("");
  const [translation, setTranslation] = useState(null);
  const [historyItems, setHistoryItems] = useState([]);

  // Camera states
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [recognitionResult, setRecognitionResult] = useState(null);

  // Editable recognition output
  const [recognizedText, setRecognizedText] = useState("");

  // Text-to-speech states
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [speechError, setSpeechError] = useState("");

  // Audio-to-text states
  const [isListening, setIsListening] = useState(false);
  const [audioError, setAudioError] = useState("");

  // Camera references
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const requestInFlightRef = useRef(false);
  const previousPredictionReadyRef = useRef(false);

  // Audio references
  const recognitionRef = useRef(null);
  const speechBaseTextRef = useRef("");

  // --------------------------------------------------
  // ADD ENTRY TO TRANSLATION HISTORY
  // --------------------------------------------------

  function addHistoryEntry({
    text,
    direction,
    status,
    confidence = null,
  }) {
    const entry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      text: text || "Uncertain",
      direction,
      status,
      confidence:
        typeof confidence === "number" && Number.isFinite(confidence)
          ? confidence
          : null,
      timestamp: new Date().toISOString(),
    };

    setHistoryItems((previous) => [entry, ...previous]);
  }

  // --------------------------------------------------
  // BACKEND HEALTH CHECK
  // --------------------------------------------------

  useEffect(() => {
    const controller = new AbortController();

    fetch(`${API_URL}/health`, {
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

  // --------------------------------------------------
  // DISPLAY CAMERA STREAM
  // --------------------------------------------------

  useEffect(() => {
    if (!cameraActive || !videoRef.current || !streamRef.current) {
      return;
    }

    const video = videoRef.current;
    video.srcObject = streamRef.current;

    video.play().catch((error) => {
      console.error("Camera playback error:", error);
      setCameraError("Could not display the camera preview.");
    });
  }, [cameraActive]);

  // --------------------------------------------------
  // SEND CAMERA FRAMES TO FASTAPI
  // --------------------------------------------------

  useEffect(() => {
    if (!cameraActive) return;

    const interval = setInterval(async () => {
      if (
        requestInFlightRef.current ||
        !videoRef.current ||
        !canvasRef.current
      ) {
        return;
      }

      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (video.readyState < 2 || !video.videoWidth) {
        return;
      }

      requestInFlightRef.current = true;

      try {
        const width = 640;
        const height = Math.round(
          (video.videoHeight / video.videoWidth) * width
        );

        canvas.width = width;
        canvas.height = height;

        const context = canvas.getContext("2d");
        context.drawImage(video, 0, 0, width, height);

        const imageBlob = await new Promise((resolve) => {
          canvas.toBlob(resolve, "image/jpeg", 0.8);
        });

        if (!imageBlob) {
          throw new Error("Could not capture camera frame.");
        }

        const response = await fetch(`${API_URL}/recognition/frame`, {
          method: "POST",
          headers: {
            "Content-Type": "image/jpeg",
          },
          body: imageBlob,
        });

        if (!response.ok) {
          const errorData = await response.json().catch(() => ({}));
          throw new Error(
            errorData.detail || "Recognition request failed."
          );
        }

        const result = await response.json();

        setRecognitionResult(result);

        if (result.prediction_ready === true) {
          if (!previousPredictionReadyRef.current) {
            const prediction =
              typeof result.prediction === "string"
                ? result.prediction.trim()
                : "";

            const isUncertain =
              !prediction ||
              ["UNCERTAIN", "UNKNOWN", "UNRECOGNIZED"].includes(
                prediction.toUpperCase()
              );

            addHistoryEntry({
              text: isUncertain ? "Uncertain" : prediction,
              direction: "Sign to Text",
              status: isUncertain ? "Uncertain" : "Successful",
              confidence: result.confidence,
            });

            previousPredictionReadyRef.current = true;
          }
        } else {
          previousPredictionReadyRef.current = false;
        }

        if (result.prediction_ready && result.prediction) {
          setRecognizedText(result.prediction);
        }

        setCameraError("");
      } catch (error) {
        console.error("Recognition error:", error);
        setCameraError(
          error.message || "Recognition connection failed."
        );
      } finally {
        requestInFlightRef.current = false;
      }
    }, 250);

    return () => clearInterval(interval);
  }, [cameraActive]);

  // --------------------------------------------------
  // CLEAN UP CAMERA AND SPEECH ON UNMOUNT
  // --------------------------------------------------

  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }

      if (recognitionRef.current) {
        recognitionRef.current.stop();
      }

      window.speechSynthesis?.cancel();
    };
  }, []);

  // --------------------------------------------------
  // AUDIO TO TEXT - START LISTENING
  // --------------------------------------------------

  function startListening() {
    setAudioError("");

    const SpeechRecognition =
      window.SpeechRecognition ||
      window.webkitSpeechRecognition;

    if (!SpeechRecognition) {
      setAudioError(
        "Speech recognition is not supported by this browser. Please try Google Chrome or type your message instead."
      );
      return;
    }

    if (recognitionRef.current) {
      recognitionRef.current.stop();
      recognitionRef.current = null;
    }

    const recognition = new SpeechRecognition();

    recognition.lang = "en-US";
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.maxAlternatives = 1;

    speechBaseTextRef.current = textInput.trim();

    recognition.onstart = () => {
      setIsListening(true);
      setAudioError("");
    };

    recognition.onresult = (event) => {
      let transcript = "";

      for (let i = 0; i < event.results.length; i++) {
        transcript += event.results[i][0].transcript;
      }

      const baseText = speechBaseTextRef.current;
      const combinedText = [baseText, transcript.trim()]
        .filter(Boolean)
        .join(" ");

      setTextInput(combinedText);
    };

    recognition.onerror = (event) => {
      console.error("Speech recognition error:", event.error);

      if (
        event.error === "not-allowed" ||
        event.error === "service-not-allowed"
      ) {
        setAudioError(
          "Microphone permission denied. Please allow microphone access in your browser."
        );
      } else if (event.error === "no-speech") {
        setAudioError(
          "No speech was detected. Please try speaking again."
        );
      } else if (event.error === "audio-capture") {
        setAudioError(
          "No microphone was found. Please check your microphone connection."
        );
      } else {
        setAudioError(
          "Speech recognition encountered a problem. Please try again."
        );
      }
    };

    recognition.onend = () => {
      setIsListening(false);
      recognitionRef.current = null;
    };

    recognitionRef.current = recognition;

    try {
      recognition.start();
    } catch (error) {
      console.error("Could not start speech recognition:", error);
      setIsListening(false);
      recognitionRef.current = null;
      setAudioError("Could not start the microphone. Please try again.");
    }
  }

  // --------------------------------------------------
  // AUDIO TO TEXT - STOP LISTENING
  // --------------------------------------------------

  function stopListening() {
    if (recognitionRef.current) {
      recognitionRef.current.stop();
      recognitionRef.current = null;
    }

    setIsListening(false);
  }

  // --------------------------------------------------
  // TEXT TO SPEECH
  // --------------------------------------------------

  function speakRecognizedText() {
    const text = recognizedText.trim();

    if (!text) {
      setSpeechError("Please enter some text before using the speaker.");
      return;
    }

    if (!("speechSynthesis" in window)) {
      setSpeechError(
        "Your browser does not support text-to-speech."
      );
      return;
    }

    window.speechSynthesis.cancel();
    setSpeechError("");

    const speech = new SpeechSynthesisUtterance(text);

    speech.lang = "en-US";
    speech.rate = 1;
    speech.pitch = 1;
    speech.volume = 1;

    speech.onstart = () => {
      setIsSpeaking(true);
      setSpeechError("");
    };

    speech.onend = () => {
      setIsSpeaking(false);
    };

    speech.onerror = (event) => {
      setIsSpeaking(false);

      if (
        event.error !== "canceled" &&
        event.error !== "interrupted"
      ) {
        setSpeechError("Speech could not be played.");
      }
    };

    window.speechSynthesis.speak(speech);
  }

  // --------------------------------------------------
  // STOP SPEAKING
  // --------------------------------------------------

  function stopSpeaking() {
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }

    setIsSpeaking(false);
    setSpeechError("");
  }

  // --------------------------------------------------
  // CURRENT PAGE AND DICTIONARY SEARCH
  // --------------------------------------------------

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

  // --------------------------------------------------
  // START CAMERA
  // --------------------------------------------------

  async function startCamera() {
    try {
      setCameraError("");
      setSpeechError("");
      setRecognitionResult(null);
      setRecognizedText("");
      previousPredictionReadyRef.current = false;

      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error(
          "Camera access is unavailable. Please use localhost or HTTPS."
        );
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: "user",
        },
        audio: false,
      });

      const response = await fetch(`${API_URL}/recognition/start`, {
        method: "POST",
      });

      if (!response.ok) {
        stream.getTracks().forEach((track) => track.stop());
        throw new Error("Could not start the recognition service.");
      }

      streamRef.current = stream;
      setCameraActive(true);
    } catch (error) {
      console.error("Camera startup error:", error);

      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }

      setCameraActive(false);

      setCameraError(
        error.name === "NotAllowedError"
          ? "Camera permission denied. Please allow camera access."
          : error.message || "Could not start the camera."
      );
    }
  }

  // --------------------------------------------------
  // STOP CAMERA
  // --------------------------------------------------

  async function stopCamera() {
    setCameraActive(false);

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    requestInFlightRef.current = false;
    previousPredictionReadyRef.current = false;

    try {
      await fetch(`${API_URL}/recognition/reset`, {
        method: "POST",
      });
    } catch (error) {
      console.error("Recognition reset error:", error);
    }

    setRecognitionResult(null);
  }

  // --------------------------------------------------
  // NAVIGATION
  // --------------------------------------------------

  function navigateTo(page) {
    // Do not add the same page to the history stack again.
    if (page === activePage) {
      setMobileMenuOpen(false);
      return;
    }

    // Remember the current section before navigating away.
    pageHistoryRef.current.push(activePage);

    if (cameraActive && page !== "sign-to-text") {
      stopCamera();
    }

    if (isListening && page !== "text-to-sign") {
      stopListening();
    }

    setActivePage(page);
    setMobileMenuOpen(false);
  }

  // --------------------------------------------------
  // OPEN DICTIONARY SIGN IN A NEW TAB
  // --------------------------------------------------

  function openSignInNewTab(sign) {
    const signUrl = new URL(window.location.href);

    signUrl.searchParams.set("sign", sign.word);

    window.open(
      signUrl.toString(),
      "_blank",
      "noopener,noreferrer"
    );
  }

  // --------------------------------------------------
  // CLEAR DICTIONARY DETAIL PAGE
  // --------------------------------------------------

  function clearDictionarySelection() {
    setSelectedSign(null);

    const url = new URL(window.location.href);
    url.searchParams.delete("sign");

    window.history.replaceState(
      {},
      "",
      `${url.pathname}${url.search}${url.hash}`
    );
  }

  // --------------------------------------------------
  // GO BACK TO PREVIOUS SECTION
  // --------------------------------------------------

  function goBack() {
    // If viewing an individual dictionary sign, return to the list.
    if (activePage === "dictionary" && selectedSign) {
      clearDictionarySelection();
      setMobileMenuOpen(false);
      return;
    }

    // Otherwise, return to the previous visited section.
    const previousPage =
      pageHistoryRef.current.pop() || "dashboard";

    if (cameraActive && previousPage !== "sign-to-text") {
      stopCamera();
    }

    if (isListening && previousPage !== "text-to-sign") {
      stopListening();
    }

    setActivePage(previousPage);
    setMobileMenuOpen(false);
  }

  // --------------------------------------------------
  // TEXT TO SIGN
  // --------------------------------------------------

  function handleTranslation(event) {
    event.preventDefault();

    const cleanedText = textInput.trim();

    if (!cleanedText) return;

    const normalizedInput = cleanedText
      .toUpperCase()
      .replace(/[^A-Z]+/g, " ")
      .trim();

    const paddedInput = ` ${normalizedInput} `;

    const matchedSigns = signs.filter((sign) => {
      const normalizedSign = sign.word
        .toUpperCase()
        .replace(/[^A-Z]+/g, " ")
        .trim();

      return paddedInput.includes(` ${normalizedSign} `);
    });

    const result = {
      text: cleanedText,
      matchedSigns,
      date: new Date().toLocaleString(),
    };

    setTranslation(result);

    addHistoryEntry({
      text: cleanedText,
      direction: "Text to Sign",
      status: matchedSigns.length > 0 ? "Successful" : "Uncertain",
      confidence: null,
    });

    if (recognitionRef.current) {
      stopListening();
    }
  }

  // --------------------------------------------------
  // DASHBOARD
  // --------------------------------------------------

 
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

        {/* Cori dashboard mascot */}
        <div className="welcome-art welcome-cori">
          <CoriDashboard />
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
                Speak or type a message and explore its available signs.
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


  // --------------------------------------------------
  // SIGN TO TEXT
  // --------------------------------------------------

  function renderSignToText() {
    return (
      <section className="module-layout">
        <div className="module-intro">
          <span className="eyebrow">ASL RECOGNITION</span>
          <h1>Sign to Text</h1>
          <p>
            Translate American Sign Language into readable text
            using your camera and the CTS recognition model.
          </p>
        </div>

        <div className="camera-placeholder">
          <div className="camera-placeholder-icon">
            <Camera size={42} />
          </div>

          <h2>Camera workspace</h2>

          <p>
            Position your hands clearly in front of the camera.
            Keep your upper body visible while signing.
          </p>

          {cameraActive ? (
            <div className="live-camera-container">
              <video
                ref={videoRef}
                className="live-camera"
                autoPlay
                muted
                playsInline
              />

              <canvas
                ref={canvasRef}
                style={{ display: "none" }}
              />

              <div className="camera-live-status">
                <span className="status-dot" />
                Camera is live
              </div>
            </div>
          ) : (
            <span className="coming-soon">
              <Activity size={14} /> Camera is currently stopped
            </span>
          )}

          {cameraError && (
            <p className="camera-error">{cameraError}</p>
          )}

          <div className="camera-controls">
            {!cameraActive ? (
              <button
                className="primary-button"
                onClick={startCamera}
                disabled={backendStatus !== "Connected"}
              >
                <Camera size={17} />
                Start Camera
              </button>
            ) : (
              <button
                className="secondary-button"
                onClick={stopCamera}
              >
                <X size={17} />
                Stop Camera
              </button>
            )}
          </div>

          {cameraActive && recognitionResult && (
            <div className="detection-status">
              <span>
                Hands: {recognitionResult.hands_detected}
              </span>
              <span>
                Face: {recognitionResult.faces_detected}
              </span>
              <span>
                Upper body:{" "}
                {recognitionResult.pose_detected ? "Yes" : "No"}
              </span>
            </div>
          )}
        </div>

        <div className="output-panel">
          <div>
            <strong>Recognized text</strong>
            <span>
              Sign using your camera or type directly into this box.
            </span>
          </div>

          <textarea
            className="recognized-text-input"
            value={recognizedText}
            onChange={(event) => setRecognizedText(event.target.value)}
            placeholder={
              cameraActive
                ? "Waiting for sign recognition, or type your own text..."
                : "Start the camera or type your message here..."
            }
            rows={3}
          />

          <div className="speech-controls">
            <button
              className="primary-button"
              onClick={speakRecognizedText}
              disabled={!recognizedText.trim()}
            >
              <Volume2 size={18} />
              {isSpeaking ? "Speaking..." : "Speak Text"}
            </button>

            {isSpeaking && (
              <button
                className="secondary-button"
                onClick={stopSpeaking}
              >
                <Square size={16} />
                Stop Speaking
              </button>
            )}
          </div>

          {speechError && (
            <p className="camera-error">{speechError}</p>
          )}

          <div className="recognition-footer">
            {cameraActive && recognitionResult && (
              <span>
                Frames: {recognitionResult.frames_collected}/30
              </span>
            )}

            {recognitionResult?.prediction_ready && (
              <span>
                Confidence:{" "}
                {(recognitionResult.confidence * 100).toFixed(1)}%
              </span>
            )}

            {!cameraActive && (
              <span>Manual editing is available.</span>
            )}
          </div>

          <p className="notice-text">
            The model currently recognizes YES and THANK YOU.
            Automatic predictions can replace your manual text when
            another prediction is made.
          </p>
        </div>
      </section>
    );
  }

  // --------------------------------------------------
  // TEXT TO SIGN
  // --------------------------------------------------

  function renderTextToSign() {
    return (
      <section className="module-layout">
        <div className="module-intro">
          <span className="eyebrow">REVERSE TRANSLATION</span>
          <h1>Text to Sign</h1>
          <p>
            Speak or type your message. CTS will look for matching
            signs in its current vocabulary.
          </p>
        </div>

        <div
          className={`audio-input-panel ${
            isListening ? "audio-panel-listening" : "audio-panel-still"
          }`}
        >
          <div className="audio-input-heading">
            <div>
              <strong>Speak your message</strong>
              <span>
                Use your microphone to convert English speech into text.
              </span>
            </div>

            <span className="audio-language-label">ENGLISH</span>
          </div>

          <div className="microphone-area">
            <button
              type="button"
              className={`microphone-button ${
                isListening ? "microphone-listening" : ""
              }`}
              onClick={isListening ? stopListening : startListening}
              aria-label={
                isListening ? "Stop listening" : "Start speaking"
              }
            >
              {isListening ? (
                <Square size={28} fill="currentColor" />
              ) : (
                <Mic size={34} />
              )}
            </button>

            <strong>
              {isListening ? "Listening..." : "Press to speak"}
            </strong>

            <span>
              {isListening
                ? "Speak clearly. Your words will appear in the message box below."
                : "Click the microphone and start speaking."}
            </span>

            {isListening && (
              <div className="listening-indicator">
                <span />
                <span />
                <span />
                <span />
                <span />
              </div>
            )}
          </div>

          {audioError && (
            <p className="camera-error">{audioError}</p>
          )}

          <p className="notice-text">
            Your browser may ask for permission to use your microphone.
          </p>
        </div>

        <form
          className="text-translation-panel"
          onSubmit={handleTranslation}
        >
          <label htmlFor="message-input">Your message</label>

          <textarea
            id="message-input"
            value={textInput}
            onChange={(event) => setTextInput(event.target.value)}
            placeholder="Speak using the microphone above or type your message here..."
            rows={5}
          />

          <div className="form-footer">
            <span>
              You can edit your spoken words or type directly here.
            </span>

            <button
              className="primary-button"
              type="submit"
              disabled={!textInput.trim()}
            >
              Find Signs <ArrowRight size={16} />
            </button>
          </div>
        </form>

        {translation && (
          <div className="output-panel">
            <div>
              <strong>Matching signs</strong>
              <span>Results for: “{translation.text}”</span>
            </div>

            <div className="text-sign-results-layout">
              <div className="text-sign-avatar">
                <Cori label="Cori – Sign Avatar" />
              </div>

              <div className="text-sign-result-details">
                {translation.matchedSigns.length > 0 ? (
                  <div className="matched-signs">
                    {translation.matchedSigns.map((sign, index) => (
                      <div
                        className="matched-sign"
                        key={`${sign.word}-${index}`}
                      >
                        <span className="sign-letter">
                          {sign.word}
                        </span>

                        <span>{sign.meaning}</span>
                      </div>
                    ))}
                  </div>
                ) : (
                  <p className="empty-output">
                    No matching signs were found in the current vocabulary.
                    Try YES or THANK YOU.
                  </p>
                )}

                <p className="notice-text">
                  Cori is displaying its available animation clip.
                  Sign-specific animations will require their corresponding
                  sign movements to be created and added later.
                </p>
              </div>
            </div>
          </div>
        )}
      </section>
    );
  }

  // --------------------------------------------------
  // DICTIONARY
  // --------------------------------------------------

  function renderDictionary() {
    if (selectedSign) {
      return (
        <section className="module-layout">
          <div className="module-intro">
            <span className="eyebrow">SIGN DICTIONARY</span>
            <h1>{selectedSign.word}</h1>
            <p>{selectedSign.meaning}</p>
          </div>

          <div className="sign-animation-panel">
            <Cori label={`Cori – ${selectedSign.word}`} fullPage />

            <button
              className="secondary-button"
              onClick={clearDictionarySelection}
            >
              <ArrowRight
                size={17}
                style={{ transform: "rotate(180deg)" }}
              />
              Back to Dictionary
            </button>
          </div>
        </section>
      );
    }

    return (
      <section className="module-layout">
        <div className="module-intro">
          <span className="eyebrow">LEARN ASL</span>
          <h1>Sign Dictionary</h1>
          <p>
            Browse the initial vocabulary selected for Connect Through
            Signs. Select a word to explore its sign.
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
            <article
              className="dictionary-card"
              key={sign.word}
              role="button"
              tabIndex={0}
              onClick={() => openSignInNewTab(sign)}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  openSignInNewTab(sign);
                }
              }}
            >
              <div className="dictionary-symbol">
                <Hand size={32} />
              </div>

              <span className="dictionary-category">
                {sign.category}
              </span>

              <h3>{sign.word}</h3>
              <p>{sign.meaning}</p>
            </article>
          ))}

          {filteredSigns.length === 0 && (
            <p className="empty-output">
              No matching signs found.
            </p>
          )}
        </div>
      </section>
    );
  }

  // --------------------------------------------------
  // HISTORY
  // --------------------------------------------------

  function renderHistory() {
    return (
      <section className="module-layout">
        <div className="module-intro">
          <span className="eyebrow">YOUR ACTIVITY</span>
          <h1>Translation History</h1>
          <p>
            Review all your translation attempts, including uncertain
            recognition results.
          </p>
        </div>

        {historyItems.length === 0 ? (
          <div className="empty-state">
            <History size={38} />
            <h2>No translations yet</h2>
            <p>
              Your Sign to Text and Text to Sign activity will appear here.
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
            {historyItems.map((item, index) => {
              const dateValue = item.timestamp
                ? new Date(item.timestamp)
                : item.date
                  ? new Date(item.date)
                  : null;

              const validDate =
                dateValue && !Number.isNaN(dateValue.getTime());

              return (
                <article
                  className="history-item"
                  key={item.id || `${item.timestamp || item.date}-${index}`}
                >
                  <div className="history-icon">
                    <Languages size={20} />
                  </div>

                  <div className="history-details">
                    <strong>{item.text || "Uncertain"}</strong>

                    <span>
                      {item.direction || "Text to Sign"}
                    </span>

                    <span>
                      {validDate
                        ? dateValue.toLocaleDateString("en-GB", {
                            day: "2-digit",
                            month: "short",
                            year: "numeric",
                          })
                        : "Date unavailable"}
                      {" • "}
                      {validDate
                        ? dateValue.toLocaleTimeString("en-US", {
                            hour: "2-digit",
                            minute: "2-digit",
                            hour12: true,
                          })
                        : "Time unavailable"}
                    </span>

                    {item.confidence !== null &&
                      item.confidence !== undefined && (
                        <span>
                          Confidence:{" "}
                          {(item.confidence * 100).toFixed(1)}%
                        </span>
                      )}
                  </div>

                  <span
                    className={`history-status ${
                      item.status === "Uncertain"
                        ? "history-uncertain"
                        : "history-success"
                    }`}
                  >
                    {item.status || "Successful"}
                  </span>
                </article>
              );
            })}
          </div>
        )}
      </section>
    );
  }

  // --------------------------------------------------
  // ABOUT & HELP
  // --------------------------------------------------

  function renderAbout() {
    return (
      <section className="module-layout">
        <div className="module-intro">
          <span className="eyebrow">ABOUT & SUPPORT</span>

          <h1>About Connect Through Signs</h1>

          <p>
            A communication platform designed to help signing
            and non-signing people understand and communicate
            with each other more easily.
          </p>
        </div>

        <div className="about-card">
          <div className="about-icon">
            <Hand size={30} />
          </div>

          <h2>About CTS</h2>

          <p>
            Connect Through Signs (CTS) is a two-way communication
            platform designed to reduce communication barriers
            between Deaf and hearing individuals. It aims to make
            sign language communication more accessible and
            convenient through sign recognition and vocabulary-based
            translation.
          </p>
        </div>

        <div className="about-card">
          <div className="about-icon">
            <Sparkles size={28} />
          </div>

          <h2>Our Mission</h2>

          <p>
            Our mission is to promote inclusive communication by
            helping people who use sign language and people who
            do not understand sign language communicate more easily.
            We believe everyone deserves the opportunity to express
            themselves and be understood.
          </p>
        </div>

        <div className="section-heading">
          <div>
            <span className="eyebrow">EXPLORE CTS</span>
            <h2>Main Features</h2>
            <p>
              Three main features support communication through CTS.
            </p>
          </div>
        </div>

        <div className="about-grid">
          <div className="about-card">
            <Camera size={25} />
            <h3>Sign to Text</h3>
            <p>
              Use your camera to recognize American Sign Language
              gestures and display recognized signs as readable text.
            </p>
          </div>

          <div className="about-card">
            <MessageSquare size={25} />
            <h3>Text to Sign</h3>
            <p>
              Speak or type an English message and find matching
              signs from the available vocabulary.
            </p>
          </div>

          <div className="about-card">
            <BookOpen size={25} />
            <h3>Sign Dictionary</h3>
            <p>
              Browse the available sign vocabulary and explore
              the meanings of individual signs.
            </p>
          </div>
        </div>

        <div className="section-heading">
          <div>
            <span className="eyebrow">USER GUIDE</span>
            <h2>Help & Support</h2>
            <p>
              Follow these instructions to use the main features
              of Connect Through Signs.
            </p>
          </div>
        </div>

        <div className="about-card">
          <div className="about-icon">
            <Camera size={27} />
          </div>

          <h2>1. How to Use Sign to Text</h2>

          <p>
            Convert your sign language gestures into readable text
            using your camera.
          </p>

          <ol>
            <li>Open the Sign to Text page.</li>
            <li>Click the Start Camera button.</li>
            <li>Allow camera permission when your browser asks.</li>
            <li>Position your hands clearly in front of the camera.</li>
            <li>Keep your upper body visible while signing.</li>
            <li>Perform a sign and wait for the recognition result.</li>
            <li>Your recognized text will appear in the output box.</li>
            <li>You can edit the text or use the Speak Text button.</li>
          </ol>
        </div>

        <div className="about-card">
          <div className="about-icon">
            <MessageSquare size={27} />
          </div>

          <h2>2. How to Use Text to Sign</h2>

          <p>
            Enter an English message through typing or speaking
            and search for matching signs.
          </p>

          <ol>
            <li>Open the Text to Sign page.</li>
            <li>Click the microphone button to speak your message.</li>
            <li>Allow microphone permission if requested.</li>
            <li>Alternatively, type your message in the text box.</li>
            <li>Edit your message if necessary.</li>
            <li>Click Find Signs.</li>
            <li>View the matching signs in the results section.</li>
          </ol>
        </div>

        <div className="about-card">
          <div className="about-icon">
            <BookOpen size={27} />
          </div>

          <h2>3. How to Use the Sign Dictionary</h2>

          <p>
            Browse and search the available sign vocabulary.
          </p>

          <ol>
            <li>Open the Sign Dictionary page.</li>
            <li>Browse the displayed signs.</li>
            <li>Use the search box to find a particular sign.</li>
            <li>Read the meaning provided with each sign.</li>
          </ol>
        </div>

        <div className="about-card">
          <div className="about-icon">
            <ShieldCheck size={27} />
          </div>

          <h2>4. Camera & Microphone Permissions</h2>

          <p>
            CTS requires permission to access your camera and
            microphone when using the related features.
          </p>

          <ul>
            <li>
              <strong>Camera:</strong> Required for Sign to Text
              recognition.
            </li>

            <li>
              <strong>Microphone:</strong> Required for spoken
              input in Text to Sign.
            </li>

            <li>
              <strong>Browser permissions:</strong> Select Allow
              when your browser requests access.
            </li>

            <li>
              You can manage these permissions through your
              browser's site settings.
            </li>
          </ul>
        </div>

        <div className="about-card">
          <div className="about-icon">
            <HelpCircle size={27} />
          </div>

          <h2>5. Common Problems & Troubleshooting</h2>

          <div className="help-troubleshooting">
            <div>
              <h3>Camera is not starting</h3>
              <p>
                Check your camera connection, allow camera access
                in your browser, and make sure another application
                is not using the camera.
              </p>
            </div>

            <div>
              <h3>Microphone is not working</h3>
              <p>
                Check your microphone connection and browser
                permissions. Try Google Chrome if speech recognition
                is unavailable.
              </p>
            </div>

            <div>
              <h3>No matching signs are found</h3>
              <p>
                Try using words from the available vocabulary,
                such as YES or THANK YOU.
              </p>
            </div>

            <div>
              <h3>Backend is disconnected</h3>
              <p>
                Make sure the CTS FastAPI backend is running
                before starting camera recognition.
              </p>
            </div>

            <div>
              <h3>Speech recognition is not supported</h3>
              <p>
                Try using Google Chrome or type your message
                directly into the text box instead.
              </p>
            </div>
          </div>
        </div>
      </section>
    );
  }

  // --------------------------------------------------
  // PAGE ROUTING
  // --------------------------------------------------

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

  // --------------------------------------------------
  // MAIN APPLICATION
  // --------------------------------------------------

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
          <div className="brand-mark">
            <Hand size={25} />
          </div>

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

                {activePage === item.id && (
                  <span className="active-mark" />
                )}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <div className="sidebar-help">
            <div className="help-symbol">
              <Sparkles size={18} />
            </div>

            <strong>Communication matters.</strong>
            <p>Every person deserves to be understood.</p>
          </div>

          <div className="sidebar-version">
            <span className="version-dot" />
            CTS · Development Preview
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

          {/* Back arrow is hidden on Dashboard. */}
          {activePage !== "dashboard" && (
            <button
              className="topbar-back-button"
              type="button"
              onClick={goBack}
              title="Go to previous page"
              aria-label="Go to previous page"
            >
              <ArrowLeft size={19} />
            </button>
          )}

          <div className="breadcrumb">
            <span>CTS</span>
            <ChevronRight size={15} />
            <strong>{currentPage?.label || "Dashboard"}</strong>
          </div>

          <div className="topbar-right">
            <div
              className={`connection-indicator ${
                backendStatus === "Connected" ? "connected" : ""
              }`}
            >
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
