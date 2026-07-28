import React, { useState, useRef, useEffect } from 'react';
import {
  Camera, Upload, RefreshCw, CheckCircle, AlertCircle, Info, Sparkles,
  FolderPlus, Video, VideoOff, BookOpen, Hand, ShieldAlert, Cpu, Activity
} from 'lucide-react';

const MUDRA_GALLERY = [
  { name: 'Pataka', meaning: 'Flag', description: 'Used to denote clouds, forest, night, river, or opening doors.' },
  { name: 'Tripataka', meaning: 'Three parts of a flag', description: 'Denotes crown, tree, thunderbolt, or lamp.' },
  { name: 'Ardhapataka', meaning: 'Half flag', description: 'Denotes leaves, knife, or a tower.' },
  { name: 'Katakamukha', meaning: 'Opening of a link', description: 'Used to show picking flowers or wearing a necklace.' },
  { name: 'Alapadma', meaning: 'Full-bloomed lotus', description: 'Denotes beauty, praise, or a bloomed lotus flower.' }
];

export default function App() {
  const [activeTab, setActiveTab] = useState('webcam'); // 'webcam', 'upload', 'library'
  const [selectedImage, setSelectedImage] = useState(null);
  const [imageFile, setImageFile] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [noHandDetected, setNoHandDetected] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  // Stats / Counters
  const [scanCount, setScanCount] = useState(0);

  // Webcam states
  const [isWebcamActive, setIsWebcamActive] = useState(false);
  const [webcamPrediction, setWebcamPrediction] = useState(null);
  const [webcamNoHand, setWebcamNoHand] = useState(false);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const animationFrameRef = useRef(null);
  const isProcessingRef = useRef(false);

  // Dataset / Training states
  const [uploadStatus, setUploadStatus] = useState('');
  const [trainStatus, setTrainStatus] = useState('');
  const [training, setTraining] = useState(false);

  const fileInputRef = useRef(null);

  // --- Image Upload Classifier ---
  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setImageFile(file);
      setSelectedImage(URL.createObjectURL(file));
      setPrediction(null);
      setNoHandDetected(false);
      setError(null);
    }
  };

  const handlePredict = async () => {
    if (!imageFile) return;
    setLoading(true);
    setError(null);
    setNoHandDetected(false);

    const formData = new FormData();
    formData.append('image', imageFile);

    try {
      const response = await fetch('http://127.0.0.1:5000/api/predict', {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();
      if (response.ok) {
        setPrediction(data);
        setScanCount((prev) => prev + 1);
      } else if (response.status === 400 && data.error?.toLowerCase().includes('no hand')) {
        setNoHandDetected(true);
        setPrediction(null);
      } else {
        setError(data.error || 'Failed to analyze image.');
      }
    } catch (err) {
      setError('Cannot connect to backend server. Ensure app.py is running on port 5000.');
    } finally {
      setLoading(false);
    }
  };

  // --- Webcam Processing Loop ---
  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } }
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play();
      }
      setIsWebcamActive(true);
      setError(null);
    } catch (err) {
      setError('Unable to access camera. Please allow camera permissions in your browser.');
    }
  };

  const stopWebcam = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject;
      stream.getTracks().forEach((track) => track.stop());
      videoRef.current.srcObject = null;
    }
    if (animationFrameRef.current) {
      clearTimeout(animationFrameRef.current);
    }
    setIsWebcamActive(false);
    setWebcamPrediction(null);
    setWebcamNoHand(false);
  };

  const processWebcamFrame = async () => {
    if (!videoRef.current || !canvasRef.current || !isWebcamActive) return;

    if (!isProcessingRef.current) {
      isProcessingRef.current = true;

      const canvas = canvasRef.current;
      const context = canvas.getContext('2d');
      canvas.width = videoRef.current.videoWidth || 640;
      canvas.height = videoRef.current.videoHeight || 480;

      context.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);

      canvas.toBlob(async (blob) => {
        if (blob) {
          const formData = new FormData();
          formData.append('image', blob, 'frame.jpg');

          try {
            const response = await fetch('http://127.0.0.1:5000/api/predict', {
              method: 'POST',
              body: formData,
            });

            if (response.ok) {
              const data = await response.json();
              setWebcamPrediction(data);
              setWebcamNoHand(false);
            } else if (response.status === 400) {
              setWebcamNoHand(true);
              setWebcamPrediction(null);
            }
          } catch (e) {
            // Silently swallow frame drops during live loop
          } finally {
            isProcessingRef.current = false;
          }
        } else {
          isProcessingRef.current = false;
        }
      }, 'image/jpeg', 0.75);
    }

    if (isWebcamActive) {
      animationFrameRef.current = setTimeout(() => {
        requestAnimationFrame(processWebcamFrame);
      }, 180); // ~5-6 FPS stream loop
    }
  };

  useEffect(() => {
    if (isWebcamActive) {
      processWebcamFrame();
    }
    return () => {
      if (animationFrameRef.current) clearTimeout(animationFrameRef.current);
    };
  }, [isWebcamActive]);

  // --- Model Training Logic ---
  const handleTrainModel = async () => {
    setTraining(true);
    setTrainStatus('Training Random Forest on landmarks...');

    try {
      const response = await fetch('http://127.0.0.1:5000/api/train', { method: 'POST' });
      const data = await response.json();
      if (response.ok) {
        setTrainStatus(`Model Retrained! Accuracy: ${data.accuracy}%`);
      } else {
        setTrainStatus(`Error: ${data.error}`);
      }
    } catch (err) {
      setTrainStatus('Failed to connect to backend server.');
    } finally {
      setTraining(false);
    }
  };

  return (
    <div style={styles.appContainer}>
      {/* Top Navbar */}
      <nav style={styles.navbar}>
        <div style={styles.navBrand}>
          <div style={styles.logoBadge}>
            <Sparkles size={20} color="#fbbf24" />
          </div>
          <div>
            <span style={styles.brandTitle}>Nrityanta AI</span>
            <span style={styles.brandBadge}>PRO v2.0</span>
          </div>
        </div>

        <div style={styles.navLinks}>
          <button
            style={{
              ...styles.navItem,
              ...(activeTab === 'webcam' ? styles.navItemActive : {})
            }}
            onClick={() => {
              setActiveTab('webcam');
              if (!isWebcamActive) startWebcam();
            }}
          >
            <Video size={16} /> Live Scanner
          </button>
          <button
            style={{
              ...styles.navItem,
              ...(activeTab === 'upload' ? styles.navItemActive : {})
            }}
            onClick={() => {
              stopWebcam();
              setActiveTab('upload');
            }}
          >
            <Upload size={16} /> Image Analyzer
          </button>
          <button
            style={{
              ...styles.navItem,
              ...(activeTab === 'library' ? styles.navItemActive : {})
            }}
            onClick={() => {
              stopWebcam();
              setActiveTab('library');
            }}
          >
            <BookOpen size={16} /> Mudra Library
          </button>
        </div>
      </nav>

      {/* Main Workspace */}
      <main style={styles.mainContent}>
        {/* Left Side: Active Workspace */}
        <div style={styles.leftColumn}>
          {activeTab === 'webcam' && (
            <div style={styles.card}>
              <div style={styles.cardHeader}>
                <div>
                  <h2 style={styles.cardTitle}>Live Gesture Recognition</h2>
                  <p style={styles.cardSub}>Place your hand within camera view for real-time identification</p>
                </div>
                <div style={styles.statusPill}>
                  <span style={isWebcamActive ? styles.dotActive : styles.dotInactive} />
                  {isWebcamActive ? 'Live Stream' : 'Offline'}
                </div>
              </div>

              <div style={styles.viewfinder}>
                <video ref={videoRef} style={styles.videoFeed} autoPlay playsInline muted />
                <canvas ref={canvasRef} style={{ display: 'none' }} />

                {/* Overlays */}
                {!isWebcamActive && (
                  <div style={styles.overlayPlaceholder}>
                    <VideoOff size={48} color="#64748b" />
                    <p style={{ marginTop: 12, fontWeight: '500' }}>Camera is currently turned off</p>
                    <button style={styles.primaryButton} onClick={startWebcam}>
                      Start Camera Feed
                    </button>
                  </div>
                )}

                {isWebcamActive && webcamNoHand && (
                  <div style={styles.noHandOverlay}>
                    <Hand size={28} color="#f59e0b" />
                    <span>No hand detected in camera view</span>
                  </div>
                )}
              </div>

              {isWebcamActive && (
                <div style={styles.controlRow}>
                  <button style={styles.dangerButton} onClick={stopWebcam}>
                    <VideoOff size={16} /> Stop Camera
                  </button>
                </div>
              )}

              {/* Live Detection Results */}
              {webcamPrediction && !webcamNoHand && (
                <div style={styles.detectionCard}>
                  <div style={styles.detectionHeader}>
                    <CheckCircle size={24} color="#10b981" />
                    <div>
                      <h3 style={styles.mudraName}>{webcamPrediction.predicted_mudra}</h3>
                      <span style={styles.confidenceTag}>{webcamPrediction.confidence}% Match Confidence</span>
                    </div>
                  </div>
                  <div style={styles.infoBox}>
                    <Info size={16} color="#3b82f6" style={{ marginRight: 8, flexShrink: 0 }} />
                    <span><strong>Meaning:</strong> {webcamPrediction.meaning}</span>
                  </div>
                </div>
              )}
            </div>
          )}

          {activeTab === 'upload' && (
            <div style={styles.card}>
              <div style={styles.cardHeader}>
                <div>
                  <h2 style={styles.cardTitle}>Image File Analysis</h2>
                  <p style={styles.cardSub}>Upload high-resolution dance photographs to evaluate hand mudras</p>
                </div>
              </div>

              <div
                style={styles.dropzone}
                onClick={() => fileInputRef.current?.click()}
              >
                {selectedImage ? (
                  <img src={selectedImage} alt="Uploaded Mudra" style={styles.previewImage} />
                ) : (
                  <div style={styles.dropzoneContent}>
                    <Upload size={38} color="#3b82f6" />
                    <p style={styles.dropTitle}>Click or drop an image file here</p>
                    <span style={styles.dropSub}>JPG, PNG, WEBP supported</span>
                  </div>
                )}
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  style={{ display: 'none' }}
                />
              </div>

              <button
                style={{
                  ...styles.primaryButton,
                  opacity: !imageFile || loading ? 0.6 : 1,
                  cursor: !imageFile || loading ? 'not-allowed' : 'pointer'
                }}
                onClick={handlePredict}
                disabled={!imageFile || loading}
              >
                {loading ? <RefreshCw size={18} className="spin" /> : 'Analyze Image Mudra'}
              </button>

              {/* "No Hand Detected" Banner */}
              {noHandDetected && (
                <div style={styles.alertBanner}>
                  <ShieldAlert size={22} color="#f59e0b" style={{ flexShrink: 0 }} />
                  <div>
                    <h4 style={styles.alertTitle}>No Hand Detected</h4>
                    <p style={styles.alertText}>
                      MediaPipe couldn't identify clear hand landmarks in this image. Please upload a clear photo with visible fingers.
                    </p>
                  </div>
                </div>
              )}

              {/* Successful Classification Card */}
              {prediction && !noHandDetected && (
                <div style={styles.detectionCard}>
                  <div style={styles.detectionHeader}>
                    <CheckCircle size={24} color="#10b981" />
                    <div>
                      <h3 style={styles.mudraName}>{prediction.predicted_mudra}</h3>
                      <span style={styles.confidenceTag}>{prediction.confidence}% Confidence</span>
                    </div>
                  </div>
                  <div style={styles.infoBox}>
                    <Info size={16} color="#3b82f6" style={{ marginRight: 8, flexShrink: 0 }} />
                    <span><strong>Meaning:</strong> {prediction.meaning}</span>
                  </div>
                  <div style={{ ...styles.infoBox, marginTop: 8 }}>
                    <Sparkles size={16} color="#f59e0b" style={{ marginRight: 8, flexShrink: 0 }} />
                    <span><strong>Rule:</strong> {prediction.classical_rule}</span>
                  </div>
                </div>
              )}
            </div>
          )}

          {activeTab === 'library' && (
            <div style={styles.card}>
              <div style={styles.cardHeader}>
                <div>
                  <h2 style={styles.cardTitle}>Mudra Reference Library</h2>
                  <p style={styles.cardSub}>Classical Bharatanatyam Single-Hand Gestures (Asamyuta Hastas)</p>
                </div>
              </div>

              <div style={styles.libraryGrid}>
                {MUDRA_GALLERY.map((mudra, idx) => (
                  <div key={idx} style={styles.libraryCard}>
                    <div style={styles.mudraHeader}>
                      <Hand size={18} color="#6366f1" />
                      <h3 style={styles.mudraTitle}>{mudra.name}</h3>
                    </div>
                    <p style={styles.mudraMeaning}>"{mudra.meaning}"</p>
                    <p style={styles.mudraDesc}>{mudra.description}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {error && (
            <div style={styles.errorBanner}>
              <AlertCircle size={20} color="#ef4444" style={{ flexShrink: 0 }} />
              <span>{error}</span>
            </div>
          )}
        </div>

        {/* Right Side: System Status & Model Control */}
        <div style={styles.rightColumn}>
          {/* Quick Metrics */}
          <div style={styles.card}>
            <h3 style={styles.sectionHeader}>
              <Activity size={18} style={{ marginRight: 8 }} /> System Performance
            </h3>

            <div style={styles.metricsGrid}>
              <div style={styles.metricCard}>
                <span style={styles.metricLabel}>Model Status</span>
                <span style={styles.metricValue}>Active</span>
              </div>
              <div style={styles.metricCard}>
                <span style={styles.metricLabel}>Total Scans</span>
                <span style={styles.metricValue}>{scanCount}</span>
              </div>
            </div>
          </div>

          {/* Model Management */}
          <div style={styles.card}>
            <h3 style={styles.sectionHeader}>
              <Cpu size={18} style={{ marginRight: 8 }} /> Classifier Management
            </h3>
            <p style={styles.cardSub}>
              Retrain the underlying Random Forest model using the active 56,000 landmark extraction dataset.
            </p>

            <button
              style={{ ...styles.secondaryButton, opacity: training ? 0.6 : 1 }}
              onClick={handleTrainModel}
              disabled={training}
            >
              {training ? <RefreshCw size={16} className="spin" /> : <FolderPlus size={16} />}
              {training ? 'Training Model...' : 'Retrain Random Forest'}
            </button>

            {trainStatus && <div style={styles.statusBox}>{trainStatus}</div>}
          </div>
        </div>
      </main>
    </div>
  );
}

// Visual Glassmorphism & UI Design Rules
const styles = {
  appContainer: {
    fontFamily: '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
    backgroundColor: '#0f172a',
    color: '#f8fafc',
    minHeight: '100vh',
    paddingBottom: 40
  },
  navbar: {
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    padding: '16px 32px',
    backgroundColor: 'rgba(30, 41, 59, 0.8)',
    backdropFilter: 'blur(12px)',
    borderBottom: '1px solid #334155',
    position: 'sticky',
    top: 0,
    zIndex: 50
  },
  navBrand: {
    display: 'flex',
    alignItems: 'center',
    gap: 12
  },
  logoBadge: {
    backgroundColor: '#312e81',
    padding: 8,
    borderRadius: 10,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center'
  },
  brandTitle: {
    fontSize: 20,
    fontWeight: 800,
    letterSpacing: '-0.5px'
  },
  brandBadge: {
    marginLeft: 8,
    fontSize: 10,
    backgroundColor: '#38bdf8',
    color: '#0f172a',
    padding: '2px 6px',
    borderRadius: 6,
    fontWeight: 700
  },
  navLinks: {
    display: 'flex',
    gap: 8
  },
  navItem: {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    backgroundColor: 'transparent',
    color: '#94a3b8',
    border: 'none',
    padding: '8px 16px',
    borderRadius: 8,
    fontSize: 14,
    fontWeight: 600,
    cursor: 'pointer',
    transition: 'all 0.2s'
  },
  navItemActive: {
    backgroundColor: '#2563eb',
    color: '#ffffff'
  },
  mainContent: {
    display: 'grid',
    gridTemplateColumns: '1fr 340px',
    gap: 24,
    maxWidth: 1280,
    margin: '32px auto 0 auto',
    padding: '0 24px'
  },
  leftColumn: {
    display: 'flex',
    flexDirection: 'column',
    gap: 24
  },
  rightColumn: {
    display: 'flex',
    flexDirection: 'column',
    gap: 24
  },
  card: {
    backgroundColor: '#1e293b',
    borderRadius: 16,
    padding: 24,
    border: '1px solid #334155',
    boxShadow: '0 10px 15px -3px rgba(0, 0, 0, 0.3)'
  },
  cardHeader: {
    display: 'flex',
    justifyContent: 'space-between',
    alignItems: 'flex-start',
    marginBottom: 20
  },
  cardTitle: {
    fontSize: 18,
    fontWeight: 700,
    margin: 0
  },
  cardSub: {
    fontSize: 13,
    color: '#94a3b8',
    marginTop: 4,
    lineHeight: 1.4
  },
  statusPill: {
    display: 'flex',
    alignItems: 'center',
    gap: 6,
    fontSize: 12,
    backgroundColor: '#0f172a',
    padding: '4px 10px',
    borderRadius: 20,
    color: '#cbd5e1'
  },
  dotActive: {
    width: 8,
    height: 8,
    borderRadius: '50%',
    backgroundColor: '#10b981'
  },
  dotInactive: {
    width: 8,
    height: 8,
    borderRadius: '50%',
    backgroundColor: '#64748b'
  },
  viewfinder: {
    position: 'relative',
    width: '100%',
    height: 380,
    backgroundColor: '#020617',
    borderRadius: 12,
    overflow: 'hidden',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    border: '1px solid #334155'
  },
  videoFeed: {
    width: '100%',
    height: '100%',
    objectFit: 'cover'
  },
  overlayPlaceholder: {
    position: 'absolute',
    textAlign: 'center',
    color: '#94a3b8'
  },
  noHandOverlay: {
    position: 'absolute',
    top: 16,
    backgroundColor: 'rgba(15, 23, 42, 0.85)',
    backdropFilter: 'blur(8px)',
    border: '1px solid #f59e0b',
    padding: '8px 16px',
    borderRadius: 20,
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    color: '#fbbf24',
    fontSize: 13,
    fontWeight: 600
  },
  controlRow: {
    marginTop: 16,
    display: 'flex',
    gap: 12
  },
  primaryButton: {
    width: '100%',
    backgroundColor: '#2563eb',
    color: '#ffffff',
    border: 'none',
    padding: '12px 20px',
    borderRadius: 8,
    fontWeight: 600,
    fontSize: 14,
    cursor: 'pointer',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    marginTop: 12
  },
  secondaryButton: {
    width: '100%',
    backgroundColor: '#334155',
    color: '#ffffff',
    border: 'none',
    padding: '12px 16px',
    borderRadius: 8,
    fontWeight: 600,
    fontSize: 14,
    cursor: 'pointer',
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    marginTop: 12
  },
  dangerButton: {
    backgroundColor: '#dc2626',
    color: '#ffffff',
    border: 'none',
    padding: '10px 16px',
    borderRadius: 8,
    fontWeight: 600,
    fontSize: 13,
    cursor: 'pointer',
    display: 'flex',
    alignItems: 'center',
    gap: 6
  },
  dropzone: {
    border: '2px dashed #475569',
    borderRadius: 12,
    height: 260,
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'center',
    cursor: 'pointer',
    backgroundColor: '#0f172a',
    overflow: 'hidden'
  },
  dropzoneContent: {
    textAlign: 'center'
  },
  dropTitle: {
    fontSize: 15,
    fontWeight: 600,
    marginTop: 12,
    color: '#cbd5e1'
  },
  dropSub: {
    fontSize: 12,
    color: '#64748b'
  },
  previewImage: {
    width: '100%',
    height: '100%',
    objectFit: 'contain'
  },
  alertBanner: {
    marginTop: 16,
    backgroundColor: 'rgba(245, 158, 11, 0.1)',
    border: '1px solid #f59e0b',
    borderRadius: 10,
    padding: 16,
    display: 'flex',
    gap: 12,
    alignItems: 'flex-start'
  },
  alertTitle: {
    margin: 0,
    fontSize: 15,
    fontWeight: 700,
    color: '#fbbf24'
  },
  alertText: {
    margin: '4px 0 0 0',
    fontSize: 13,
    color: '#cbd5e1',
    lineHeight: 1.4
  },
  detectionCard: {
    marginTop: 16,
    backgroundColor: '#0f172a',
    border: '1px solid #10b981',
    borderRadius: 12,
    padding: 16
  },
  detectionHeader: {
    display: 'flex',
    alignItems: 'center',
    gap: 12,
    marginBottom: 12
  },
  mudraName: {
    fontSize: 20,
    fontWeight: 800,
    color: '#34d399',
    margin: 0
  },
  confidenceTag: {
    fontSize: 12,
    color: '#10b981',
    fontWeight: 600
  },
  infoBox: {
    display: 'flex',
    alignItems: 'center',
    fontSize: 13,
    color: '#cbd5e1',
    backgroundColor: '#1e293b',
    padding: '8px 12px',
    borderRadius: 6
  },
  libraryGrid: {
    display: 'grid',
    gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
    gap: 16
  },
  libraryCard: {
    backgroundColor: '#0f172a',
    border: '1px solid #334155',
    padding: 16,
    borderRadius: 10
  },
  mudraHeader: {
    display: 'flex',
    alignItems: 'center',
    gap: 8,
    marginBottom: 4
  },
  mudraTitle: {
    fontSize: 16,
    fontWeight: 700,
    margin: 0
  },
  mudraMeaning: {
    fontSize: 12,
    color: '#818cf8',
    fontStyle: 'italic',
    margin: '0 0 8px 0'
  },
  mudraDesc: {
    fontSize: 12,
    color: '#94a3b8',
    margin: 0,
    lineHeight: 1.4
  },
  sectionHeader: {
    fontSize: 15,
    fontWeight: 700,
    display: 'flex',
    alignItems: 'center',
    margin: '0 0 12px 0'
  },
  metricsGrid: {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr',
    gap: 12
  },
  metricCard: {
    backgroundColor: '#0f172a',
    padding: 12,
    borderRadius: 8,
    textAlign: 'center'
  },
  metricLabel: {
    display: 'block',
    fontSize: 11,
    color: '#64748b',
    textTransform: 'uppercase',
    fontWeight: 700
  },
  metricValue: {
    fontSize: 18,
    fontWeight: 800,
    color: '#38bdf8',
    marginTop: 4,
    display: 'block'
  },
  statusBox: {
    marginTop: 12,
    fontSize: 12,
    color: '#38bdf8',
    backgroundColor: '#0f172a',
    padding: 10,
    borderRadius: 6,
    textAlign: 'center'
  },
  errorBanner: {
    backgroundColor: 'rgba(239, 68, 68, 0.1)',
    border: '1px solid #ef4444',
    padding: 12,
    borderRadius: 8,
    color: '#fca5a5',
    fontSize: 13,
    display: 'flex',
    alignItems: 'center',
    gap: 8
  }
};