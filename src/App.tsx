import React, { useEffect, useRef, useState } from 'react';
import { 
  Camera, Square, Play, Music, Loader2, 
  Activity, Cpu, ScanFace, Info, Sun, Moon, Volume2, VolumeX, 
  Sparkles, Heart, Wand2, Layers, Hand, HandMetal, Smile, Zap, RefreshCw, X, HelpCircle, BookOpen, CheckCircle2,
  Palette, Download, Laptop, Wifi, Monitor, AlertTriangle, Aperture, Eye, Compass
} from 'lucide-react';
import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import { HandLandmarker, FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { motion, AnimatePresence } from 'motion/react';
import * as Tone from 'tone';

let hoverSynth: Tone.Synth | null = null;

async function initAudio() {
  if (Tone.context.state !== 'running') {
    await Tone.start().catch(() => {});
  }
  if (!hoverSynth) {
    hoverSynth = new Tone.Synth({
      oscillator: { type: 'sine' },
      envelope: { attack: 0.01, decay: 0.1, sustain: 0, release: 0.01 }
    }).toDestination();
    hoverSynth.volume.value = -18;
  }
}

interface SmoothedBox {
  x: number;
  y: number;
  width: number;
  height: number;
  class: string;
  score: number;
  opacity: number;
  labelX: number;
  labelY: number;
}

interface VisualParticle {
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  color: string;
  symbol?: string;
  alpha: number;
  life: number;
  maxLife: number;
}

// Procedural Synth Soundscape Engine
class ProceduralMusicEngine {
  audioContext: AudioContext | null = null;
  isPlaying: boolean = false;
  isMuted: boolean = false;
  currentVibe: string = 'minimalist ambient drone, quiet';
  targetVibe: string = 'minimalist ambient drone, quiet';
  vibeBlend: number = 1.0;
  nextNoteTime: number = 0;
  timerID: number | null = null;
  masterGain: GainNode | null = null;
  
  scales: Record<string, number[]> = {
    major: [0, 2, 4, 5, 7, 9, 11],
    minor: [0, 2, 3, 5, 7, 8, 10],
    pentatonic: [0, 2, 4, 7, 9],
    cyberpunk: [0, 3, 7, 8, 10],
    drone: [0, 7],
    melancholic: [0, 2, 3, 7, 8],
    dissonant: [0, 1, 6, 7, 11],
    tribal: [0, 3, 5, 7, 10]
  };

  delayNode: DelayNode | null = null;
  feedbackGain: GainNode | null = null;
  lastAirSoundTime: number = 0;

  init() {
    if (!this.audioContext || this.audioContext.state === 'closed') {
      this.audioContext = new (window.AudioContext || (window as any).webkitAudioContext)();
      this.masterGain = this.audioContext.createGain();
      this.masterGain.gain.value = this.isMuted ? 0 : 0.8;
      this.masterGain.connect(this.audioContext.destination);

      // Shared Reverb / Echo Bus to prevent node leaks
      this.delayNode = this.audioContext.createDelay();
      this.delayNode.delayTime.value = 0.28;
      this.feedbackGain = this.audioContext.createGain();
      this.feedbackGain.gain.value = 0.25;

      this.delayNode.connect(this.feedbackGain);
      this.feedbackGain.connect(this.delayNode);
      this.delayNode.connect(this.masterGain);
    }
  }

  setMuted(muted: boolean) {
    this.isMuted = muted;
    if (this.masterGain && this.audioContext) {
      this.masterGain.gain.setValueAtTime(muted ? 0 : 0.8, this.audioContext.currentTime);
    }
  }

  setVibe(vibe: string) {
    if (this.targetVibe !== vibe) {
      if (this.vibeBlend >= 1.0) {
        this.currentVibe = this.targetVibe;
      }
      this.targetVibe = vibe;
      this.vibeBlend = 0.0;
    }
  }

  start() {
    this.init();
    if (this.audioContext && this.audioContext.state === 'suspended') {
      this.audioContext.resume();
    }
    this.isPlaying = true;
    this.nextNoteTime = this.audioContext ? this.audioContext.currentTime + 0.1 : 0;
    this.scheduleNext();
  }

  stop() {
    this.isPlaying = false;
    if (this.timerID !== null) {
      clearTimeout(this.timerID);
      this.timerID = null;
    }
    if (this.audioContext && this.audioContext.state !== 'closed') {
      try {
        this.audioContext.close();
      } catch (e) {}
      this.audioContext = null;
    }
  }

  playNote(freq: number, type: OscillatorType, duration: number, vol: number, attack: number, time: number) {
    if (!this.audioContext || this.audioContext.state === 'closed' || !this.masterGain || this.isMuted) return;
    
    const noteGain = this.audioContext.createGain();
    noteGain.connect(this.masterGain);
    if (this.delayNode) {
      noteGain.connect(this.delayNode);
    }
    
    const now = time;
    noteGain.gain.setValueAtTime(0, now);
    noteGain.gain.linearRampToValueAtTime(vol, now + attack);
    noteGain.gain.exponentialRampToValueAtTime(0.001, now + duration);

    const osc = this.audioContext.createOscillator();
    const filter = this.audioContext.createBiquadFilter();
    
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(freq * 2.5, now);
    filter.frequency.linearRampToValueAtTime(freq * 4, now + attack);
    filter.frequency.linearRampToValueAtTime(freq * 1.2, now + duration);
    
    osc.connect(filter);
    filter.connect(noteGain);
    
    osc.start(now);
    osc.stop(now + duration);

    // Auto disconnect nodes after note finishes to prevent memory leaks
    setTimeout(() => {
      try {
        osc.disconnect();
        filter.disconnect();
        noteGain.disconnect();
      } catch (e) {}
    }, (duration + 0.2) * 1000);
  }

  // Trigger high-frequency gesture flourish effects (Peace sign, Thumbs up, Heart, Fist)
  triggerGestureFlourish(gesture: string, posX: number = 0.5) {
    if (!this.audioContext || this.isMuted || !this.masterGain) return;
    const now = this.audioContext.currentTime;
    
    // Root base note modulated by hand position across horizontal screen
    const baseFreq = 261.63 * Math.pow(2, (posX - 0.5) * 0.8); // C4 +/- pitch shift

    if (gesture === 'peace') {
      // Harmonic chime arpeggio
      [0, 4, 7, 12, 16].forEach((semitone, i) => {
        const freq = baseFreq * Math.pow(2, semitone / 12);
        this.playNote(freq, 'sine', 1.2, 0.12, 0.02, now + i * 0.08);
      });
    } else if (gesture === 'thumbs_up') {
      // Major victory chord
      [0, 4, 7, 11].forEach((semitone) => {
        const freq = baseFreq * Math.pow(2, semitone / 12);
        this.playNote(freq, 'triangle', 2.0, 0.1, 0.05, now);
      });
    } else if (gesture === 'heart') {
      // Warm synth chord swell
      [0, 3, 7, 10, 14].forEach((semitone, i) => {
        const freq = (baseFreq * 0.75) * Math.pow(2, semitone / 12);
        this.playNote(freq, 'sine', 2.8, 0.12, 0.4, now + i * 0.1);
      });
    } else if (gesture === 'fist') {
      // Sub bass drop
      const bassFreq = 65.41; // C2
      this.playNote(bassFreq, 'sawtooth', 1.5, 0.2, 0.01, now);
    } else if (gesture === 'pointing') {
      // Laser synth lead note
      const leadFreq = baseFreq * 2;
      this.playNote(leadFreq, 'sawtooth', 0.6, 0.08, 0.01, now);
    } else if (gesture === 'rock') {
      // Heavy metal synth lead power riff!
      [0, 7, 12, 10, 12].forEach((semitone, i) => {
        const freq = baseFreq * Math.pow(2, semitone / 12);
        this.playNote(freq, 'sawtooth', 0.8, 0.14, 0.01, now + i * 0.09);
      });
    } else if (gesture === 'ok') {
      // Cosmic shimmer pentatonic
      [0, 2, 4, 7, 9, 12].forEach((semitone, i) => {
        const freq = baseFreq * Math.pow(2, semitone / 12);
        this.playNote(freq, 'sine', 1.5, 0.08, 0.03, now + i * 0.05);
      });
    }
  }

  triggerWinkChime(posX: number) {
    if (!this.audioContext) return;
    const now = this.audioContext.currentTime;
    const freq = 523.25 * Math.pow(2, (posX - 0.5) * 0.5); // C5
    [0, 7, 12, 19].forEach((semitone, i) => {
      this.playNote(freq * Math.pow(2, semitone / 12), 'triangle', 1.0, 0.09, 0.01, now + i * 0.05);
    });
  }

  triggerAirDrawSound(normY: number) {
    if (!this.audioContext || this.isMuted) return;
    const now = this.audioContext.currentTime;
    const scale = [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33, 659.25, 783.99, 880.00];
    const idx = Math.min(scale.length - 1, Math.max(0, Math.floor((1 - Math.min(1, Math.max(0, normY))) * scale.length)));
    const freq = scale[idx];
    this.playNote(freq, 'sine', 0.2, 0.06, 0.01, now);
  }

  getTempoForVibe(vibe: string): number {
    if (vibe.includes('tribal') || vibe.includes('rhythmic')) return 95;
    if (vibe.includes('cyberpunk') || vibe.includes('electronic')) return 65;
    return 42;
  }

  scheduleNext() {
    if (!this.isPlaying || !this.audioContext) return;
    
    if (this.audioContext.state === 'suspended') {
      this.audioContext.resume();
    }
    
    while (this.nextNoteTime < this.audioContext.currentTime + 0.5) {
      if (this.vibeBlend < 1.0) {
        this.vibeBlend += 0.02;
        if (this.vibeBlend > 1.0) this.vibeBlend = 1.0;
      }

      if (this.vibeBlend < 1.0) {
        const currentWeight = Math.cos(this.vibeBlend * 0.5 * Math.PI);
        const targetWeight = Math.sin(this.vibeBlend * 0.5 * Math.PI);
        this.generateTickForVibe(this.currentVibe, currentWeight, this.nextNoteTime);
        this.generateTickForVibe(this.targetVibe, targetWeight, this.nextNoteTime);
      } else {
        this.generateTickForVibe(this.targetVibe, 1.0, this.nextNoteTime);
      }
      
      const currentTempo = this.getTempoForVibe(this.currentVibe);
      const targetTempo = this.getTempoForVibe(this.targetVibe);
      const tempo = currentTempo * (1 - this.vibeBlend) + targetTempo * this.vibeBlend;
      
      const secondsPerBeat = 60.0 / tempo;
      this.nextNoteTime += secondsPerBeat;
    }
    
    this.timerID = window.setTimeout(() => this.scheduleNext(), 60);
  }

  generateTickForVibe(vibe: string, weight: number, time: number) {
    if (weight <= 0.01) return;
    
    const isCyberpunk = vibe.includes('cyberpunk') || vibe.includes('electronic');
    const isTribal = vibe.includes('tribal') || vibe.includes('rhythmic') || vibe.includes('happy');
    const isAcoustic = vibe.includes('acoustic') || vibe.includes('guitar');
    const isAmbient = vibe.includes('ambient') || vibe.includes('drone');
    const isSad = vibe.includes('sad') || vibe.includes('melancholy');
    const isTense = vibe.includes('angry') || vibe.includes('fear') || vibe.includes('disgust');
    
    let scale = this.scales.pentatonic;
    let baseNote = 48; // C3
    let oscType: OscillatorType = 'sine';
    let vol = 0.08;
    let duration = 6.0;
    let attack = 2.5;

    if (isCyberpunk) {
      scale = this.scales.cyberpunk;
      baseNote = 36;
      oscType = 'sawtooth';
      vol = 0.05;
      duration = 4.0;
      attack = 1.8;
    } else if (isTribal) {
      scale = this.scales.tribal;
      baseNote = 43;
      oscType = 'square';
      vol = 0.06;
      duration = 1.8;
      attack = 0.1;
    } else if (isSad) {
      scale = this.scales.melancholic;
      baseNote = 48;
      oscType = 'sine';
      vol = 0.08;
      duration = 7.5;
      attack = 3.5;
    } else if (isTense) {
      scale = this.scales.dissonant;
      baseNote = 36;
      oscType = 'sawtooth';
      vol = 0.05;
      duration = 4.5;
      attack = 1.2;
    } else if (isAcoustic) {
      scale = this.scales.major;
      baseNote = 48;
      oscType = 'sine';
      vol = 0.08;
      duration = 5.0;
      attack = 1.8;
    } else if (isAmbient) {
      scale = this.scales.drone;
      baseNote = 36;
      oscType = 'sine';
      vol = 0.11;
      duration = 9.0;
      attack = 4.5;
    }

    vol *= weight;

    if (Math.random() > 0.35) {
      const noteIndex = scale[Math.floor(Math.random() * scale.length)];
      const freq = 440 * Math.pow(2, (baseNote + noteIndex - 69) / 12);
      this.playNote(freq, oscType, duration, vol, attack, time);
    }
    
    if (Math.random() > 0.65) {
      const bassFreq = 440 * Math.pow(2, (baseNote - 12 - 69) / 12);
      this.playNote(bassFreq, 'sine', duration * 1.8, vol * 1.3, attack * 1.8, time);
    }
  }
}

// Hand Gesture Recognition Helper with Palm Scale Normalization & Multi-Joint Precision
function classifyHandGesture(landmarks: { x: number; y: number; z: number }[]) {
  if (!landmarks || landmarks.length < 21) return { gesture: 'none', symbol: '', label: '' };

  const wrist = landmarks[0];
  const thumbTip = landmarks[4];
  const thumbMcp = landmarks[2];
  const indexTip = landmarks[8];
  const indexPip = landmarks[6];
  const indexMcp = landmarks[5];
  const middleTip = landmarks[12];
  const middlePip = landmarks[10];
  const middleMcp = landmarks[9];
  const ringTip = landmarks[16];
  const ringPip = landmarks[14];
  const ringMcp = landmarks[13];
  const pinkyTip = landmarks[20];
  const pinkyPip = landmarks[18];
  const pinkyMcp = landmarks[17];

  const dist = (p1: any, p2: any) => Math.hypot(p1.x - p2.x, p1.y - p2.y);

  // Palm scale reference (distance between wrist and middle finger MCP base joint)
  const handScale = Math.max(0.08, dist(wrist, middleMcp));

  // Joint-relative Extension & Fold detection
  const isIndexExt = dist(indexTip, wrist) > handScale * 1.3 && dist(indexTip, indexMcp) > dist(indexPip, indexMcp) * 1.15;
  const isMiddleExt = dist(middleTip, wrist) > handScale * 1.3 && dist(middleTip, middleMcp) > dist(middlePip, middleMcp) * 1.15;
  const isRingExt = dist(ringTip, wrist) > handScale * 1.3 && dist(ringTip, ringMcp) > dist(ringPip, ringMcp) * 1.15;
  const isPinkyExt = dist(pinkyTip, wrist) > handScale * 1.3 && dist(pinkyTip, pinkyMcp) > dist(pinkyPip, pinkyMcp) * 1.15;
  const isThumbExt = dist(thumbTip, indexMcp) > handScale * 0.75;

  const isIndexFold = dist(indexTip, indexMcp) < handScale * 0.8 || dist(indexTip, wrist) < dist(indexPip, wrist);
  const isMiddleFold = dist(middleTip, middleMcp) < handScale * 0.8 || dist(middleTip, wrist) < dist(middlePip, wrist);
  const isRingFold = dist(ringTip, ringMcp) < handScale * 0.8 || dist(ringTip, wrist) < dist(ringPip, wrist);
  const isPinkyFold = dist(pinkyTip, pinkyMcp) < handScale * 0.8 || dist(pinkyTip, wrist) < dist(pinkyPip, wrist);

  // Pinch / Precision check (distance between thumb tip and index tip relative to hand scale)
  const pinchDist = dist(indexTip, thumbTip);
  const isPinching = pinchDist < handScale * 0.38;

  // 1. Pinch / Precision 👌
  if (isPinching) {
    return { gesture: 'ok', symbol: '👌', label: 'PINCH / THEREMIN SPARK' };
  }

  // 2. Rock / Metal Horns 🤘 (Index & Pinky extended, Middle & Ring folded)
  if (isIndexExt && isPinkyExt && isMiddleFold && isRingFold) {
    return { gesture: 'rock', symbol: '🤘', label: 'ROCK / METAL SHRED' };
  }

  // 3. Peace Sign ✌️ (Index & Middle extended, Ring & Pinky folded)
  if (isIndexExt && isMiddleExt && isRingFold && isPinkyFold) {
    return { gesture: 'peace', symbol: '✌️', label: 'PEACE & HARMONY' };
  }

  // 4. Thumbs Up 👍 (Thumb extended upward above MCPs, other fingers folded)
  if (thumbTip.y < indexMcp.y && isIndexFold && isMiddleFold && isRingFold && isPinkyFold) {
    return { gesture: 'thumbs_up', symbol: '👍', label: 'THUMBS UP / EUPHORIA' };
  }

  // 5. Heart / Love Sign 🫶 (Thumb, Index, Pinky extended with Middle/Ring folded, or Love)
  if (isThumbExt && isIndexExt && isPinkyExt && isMiddleFold && isRingFold) {
    return { gesture: 'heart', symbol: '🫶', label: 'HEART & LOVE' };
  }

  // 6. Pointing Finger 👆 (Index extended, others folded)
  if (isIndexExt && isMiddleFold && isRingFold && isPinkyFold) {
    return { gesture: 'pointing', symbol: '👆', label: 'AIR CANVAS LASER' };
  }

  // 7. Fist ✊ (All 4 fingers folded)
  if (isIndexFold && isMiddleFold && isRingFold && isPinkyFold) {
    return { gesture: 'fist', symbol: '✊', label: 'FIST / POWER DROP' };
  }

  // 8. Open Palm ✋ (All fingers extended)
  if (isIndexExt && isMiddleExt && isRingExt && isPinkyExt) {
    return { gesture: 'open_palm', symbol: '✋', label: 'OPEN PALM / REVERB' };
  }

  return { gesture: 'none', symbol: '', label: '' };
}

// Fallback Vibe Mapper
const VIBE_MAP: Record<string, string> = {
  person: "ethereal ambient drone, calm",
  'cell phone': "cyberpunk synthwave, electronic",
  laptop: "cyberpunk synthwave, electronic",
  tv: "cyberpunk synthwave, electronic",
  cup: "coffee shop jazz, chill acoustic",
  bottle: "coffee shop jazz, chill acoustic",
  cat: "playful acoustic guitar, happy melody",
  dog: "playful acoustic guitar, happy melody",
  car: "driving rock beat, fast tempo",
  chair: "ambient drone, relaxing",
  'potted plant': "ethereal flute, ambient nature",
  book: "classical piano, focused",
};

function getVibeForObjects(objects: string[]) {
  if (objects.length === 0) return "minimalist ambient drone, quiet";
  const vibes = new Set<string>();
  for (const obj of objects) {
    vibes.add(VIBE_MAP[obj] || "chill lofi beat");
  }
  return Array.from(vibes).slice(0, 2).join(", ");
}

export default function App() {
  const [isPlaying, setIsPlaying] = useState(false);
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [status, setStatus] = useState('Loading Vision AI Models...');
  const [currentPrompt, setCurrentPrompt] = useState('Waiting for camera feed...');
  const [artQuote, setArtQuote] = useState('Vision Sync living artwork.');
  const [isModelLoaded, setIsModelLoaded] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [isInfoOpen, setIsInfoOpen] = useState(false);
  const [isGuideOpen, setIsGuideOpen] = useState(false);
  const [isMuted, setIsMuted] = useState(false);
  const [showRequirementBanner, setShowRequirementBanner] = useState(true);
  const [activeTab, setActiveTab] = useState<'biometrics' | 'entities' | 'hand'>('biometrics');
  
  // Hand Rendering Engine Theme State
  const [handStyle, setHandStyle] = useState<'cyberpunk' | 'hologram' | 'astral' | 'emerald'>('cyberpunk');

  const captureArtworkSnapshot = () => {
    playHoverSound();
    const overlayCanvas = canvasRef.current;
    if (!overlayCanvas) return;

    const video = videoRef.current;
    const snapshotCanvas = document.createElement('canvas');
    snapshotCanvas.width = overlayCanvas.width || 1280;
    snapshotCanvas.height = overlayCanvas.height || 720;
    const ctx = snapshotCanvas.getContext('2d');

    if (ctx) {
      // 1. Render Video Feed Mirrored Horizontally
      if (video && video.readyState >= 2) {
        ctx.save();
        ctx.translate(snapshotCanvas.width, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(video, 0, 0, snapshotCanvas.width, snapshotCanvas.height);
        ctx.restore();
      } else {
        ctx.fillStyle = '#0f172a';
        ctx.fillRect(0, 0, snapshotCanvas.width, snapshotCanvas.height);
      }

      // 2. Composite Artwork Overlay Canvas
      ctx.drawImage(overlayCanvas, 0, 0, snapshotCanvas.width, snapshotCanvas.height);

      // 3. Export PNG Snapshot
      const link = document.createElement('a');
      link.download = `vision-sync-snapshot-${Date.now()}.png`;
      link.href = snapshotCanvas.toDataURL('image/png');
      link.click();
    }
  };
  
  // Active Emote / Gesture State & AR Filter Mode
  const [activeGesture, setActiveGesture] = useState<{ gesture: string; symbol: string; label: string }>({ gesture: 'none', symbol: '', label: '' });
  const [lastSurpriseEmote, setLastSurpriseEmote] = useState<string | null>(null);
  const [arFilterMode, setArFilterMode] = useState<'cyber_visor' | 'neon_halo' | 'sparkle_aura' | 'none'>('cyber_visor');

  // Theme state
  const [theme, setTheme] = useState<'dark' | 'light'>(() => {
    return (localStorage.getItem('vision_sync_theme') as 'dark' | 'light') || 'dark';
  });
  const themeRef = useRef<'dark' | 'light'>(theme);

  const [consoleState, setConsoleState] = useState({
    emotion: 'neutral',
    objects: [] as string[],
    blendshapes: { smile: 0, frown: 0, mouthOpen: 0, browRaise: 0, eyeBlink: 0, pucker: 0 },
    handsDetected: 0
  });
  
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const faceCanvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const proceduralEngineRef = useRef<ProceduralMusicEngine | null>(null);
  
  const objectModelRef = useRef<cocoSsd.ObjectDetection | null>(null);
  const faceLandmarkerRef = useRef<FaceLandmarker | null>(null);
  const handLandmarkerRef = useRef<HandLandmarker | null>(null);

  const isPlayingRef = useRef(false);
  const lastStateRef = useRef<string>("");
  const pendingStateRef = useRef<string | null>(null);
  const vibeTimeoutRef = useRef<any>(null);
  const lastStateUpdateTimeRef = useRef<number>(0);
  const lastGestureTriggerTimeRef = useRef<number>(0);
  const detectLoopRef = useRef<number | null>(null);
  
  const smoothedBoxesRef = useRef<Map<string, SmoothedBox>>(new Map());
  const smoothedBlendshapesRef = useRef({ smile: 0, frown: 0, mouthOpen: 0, browRaise: 0, eyeBlink: 0, pucker: 0 });
  const smoothedHandLandmarksRef = useRef<{ x: number; y: number; z: number }[][]>([]);
  const smoothedFaceLandmarksRef = useRef<{ x: number; y: number; z: number }[]>([]);
  
  // Visual Particle System & Laser Trail FX
  const particlesRef = useRef<VisualParticle[]>([]);
  const laserTrailRef = useRef<{ x: number; y: number; time: number }[]>([]);
  const lastWinkTimeRef = useRef<number>(0);
  const lastMouthCannonTimeRef = useRef<number>(0);
  const arFilterModeRef = useRef<'cyber_visor' | 'neon_halo' | 'sparkle_aura' | 'none'>('cyber_visor');

  // Decoupled ML Cache
  const latestPredictionsRef = useRef<cocoSsd.DetectedObject[]>([]);
  const latestFaceResultRef = useRef<any>(null);
  const latestHandResultRef = useRef<any>(null);
  const lastObjDetectTimeRef = useRef<number>(0);
  const lastFaceDetectTimeRef = useRef<number>(0);
  const lastHandDetectTimeRef = useRef<number>(0);

  const handStyleRef = useRef<'cyberpunk' | 'hologram' | 'astral' | 'emerald'>(handStyle);

  useEffect(() => {
    handStyleRef.current = handStyle;
  }, [handStyle]);

  useEffect(() => {
    arFilterModeRef.current = arFilterMode;
  }, [arFilterMode]);

  useEffect(() => {
    themeRef.current = theme;
    localStorage.setItem('vision_sync_theme', theme);
  }, [theme]);

  const toggleTheme = () => {
    playHoverSound();
    setTheme(prev => prev === 'dark' ? 'light' : 'dark');
  };

  const toggleMute = () => {
    playHoverSound();
    const nextMuted = !isMuted;
    setIsMuted(nextMuted);
    if (proceduralEngineRef.current) {
      proceduralEngineRef.current.setMuted(nextMuted);
    }
  };

  const playHoverSound = () => {
    if (isMuted) return;
    try {
      initAudio();
      if (!hoverSynth || Tone.context.state !== 'running') return;
      const now = Tone.now();
      hoverSynth.triggerAttackRelease(theme === 'dark' ? 880 : 700, 0.08, now);
    } catch (e) {}
  };

  useEffect(() => {
    const handleInteraction = () => initAudio();
    window.addEventListener('click', handleInteraction, { once: true });
    window.addEventListener('touchstart', handleInteraction, { once: true });
    return () => {
      window.removeEventListener('click', handleInteraction);
      window.removeEventListener('touchstart', handleInteraction);
    };
  }, []);

  // Load Vision AI Models (TensorFlow COCO-SSD + MediaPipe Face & Hand Landmarkers)
  useEffect(() => {
    const loadModels = async () => {
      try {
        setStatus('Loading Models...');

        // 1. TensorFlow COCO-SSD Object Detection
        try {
          await tf.ready();
          const cocoModel = await cocoSsd.load();
          objectModelRef.current = cocoModel;
        } catch (cocoErr) {
          console.warn("COCO-SSD model failed to load, proceeding with hand & face tracking:", cocoErr);
        }

        // 2. MediaPipe Vision WASM Resolver
        let vision;
        try {
          vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32/wasm"
          );
        } catch (wasmErr) {
          console.warn("Primary WASM CDN failed, trying unpkg fallback:", wasmErr);
          vision = await FilesetResolver.forVisionTasks(
            "https://unpkg.com/@mediapipe/tasks-vision@0.10.32/wasm"
          );
        }

        if (vision) {
          // Face Landmarker
          try {
            const faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
              baseOptions: {
                modelAssetPath: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
                delegate: "GPU"
              },
              outputFaceBlendshapes: true,
              runningMode: "VIDEO",
              numFaces: 1,
              minFaceDetectionConfidence: 0.5,
              minFacePresenceConfidence: 0.5,
              minTrackingConfidence: 0.5
            });
            faceLandmarkerRef.current = faceLandmarker;
          } catch (e) {
            try {
              const faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
                baseOptions: {
                  modelAssetPath: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
                  delegate: "CPU"
                },
                outputFaceBlendshapes: true,
                runningMode: "VIDEO",
                numFaces: 1,
                minFaceDetectionConfidence: 0.5,
                minFacePresenceConfidence: 0.5,
                minTrackingConfidence: 0.5
              });
              faceLandmarkerRef.current = faceLandmarker;
            } catch (err) {
              console.warn("Face landmarker failed to initialize:", err);
            }
          }

          // Hand Landmarker
          try {
            const handLandmarker = await HandLandmarker.createFromOptions(vision, {
              baseOptions: {
                modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
                delegate: "GPU"
              },
              runningMode: "VIDEO",
              numHands: 2,
              minHandDetectionConfidence: 0.5,
              minHandPresenceConfidence: 0.5,
              minTrackingConfidence: 0.5
            });
            handLandmarkerRef.current = handLandmarker;
          } catch (e) {
            try {
              const handLandmarker = await HandLandmarker.createFromOptions(vision, {
                baseOptions: {
                  modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
                  delegate: "CPU"
                },
                runningMode: "VIDEO",
                numHands: 2,
                minHandDetectionConfidence: 0.5,
                minHandPresenceConfidence: 0.5,
                minTrackingConfidence: 0.5
              });
              handLandmarkerRef.current = handLandmarker;
            } catch (err) {
              console.warn("Hand landmarker failed to initialize:", err);
            }
          }
        }

        proceduralEngineRef.current = new ProceduralMusicEngine();

        setIsModelLoaded(true);
        setStatus('Ready');
      } catch (err: any) {
        console.error("Failed to load vision models:", err);
        // Even if an outer error occurs, allow session if procedural engine ready
        proceduralEngineRef.current = new ProceduralMusicEngine();
        setIsModelLoaded(true);
        setStatus('Ready (Basic Mode)');
      }
    };
    
    loadModels();
    
    return () => {
      stopSession();
    };
  }, []);

  // Particle explosion spawn helper
  const spawnParticleBurst = (x: number, y: number, symbol: string, count: number = 20) => {
    const newParticles: VisualParticle[] = [];
    const colors = themeRef.current === 'light' 
      ? ['#4f46e5', '#2563eb', '#ec4899', '#f59e0b', '#10b981']
      : ['#818cf8', '#60a5fa', '#f472b6', '#fbbf24', '#34d399'];

    for (let i = 0; i < count; i++) {
      const angle = Math.random() * Math.PI * 2;
      const speed = 2 + Math.random() * 6;
      newParticles.push({
        x,
        y,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 1,
        size: 8 + Math.random() * 16,
        color: colors[Math.floor(Math.random() * colors.length)],
        symbol: Math.random() > 0.4 ? symbol : ['✨', '🌟', '💥', '🎵'][Math.floor(Math.random() * 4)],
        alpha: 1,
        life: 0,
        maxLife: 40 + Math.random() * 30
      });
    }

    particlesRef.current = [...particlesRef.current, ...newParticles].slice(-120);
  };

  // Server API Call for Gemini Vibe & Quote
  const fetchGeminiVibe = async (objects: string[], emotion: string, gesture: string) => {
    try {
      const response = await fetch('/api/gemini-vibe', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ objects, emotion, handGesture: gesture })
      });
      if (response.ok) {
        const data = await response.json();
        if (data.vibe) setCurrentPrompt(data.vibe);
        if (data.quote) setArtQuote(data.quote);
        if (proceduralEngineRef.current && data.vibe) {
          proceduralEngineRef.current.setVibe(data.vibe);
        }
      } else {
        const fallback = getVibeForObjects(objects) + `, ${emotion} mood`;
        setCurrentPrompt(fallback);
      }
    } catch (e) {
      const fallback = getVibeForObjects(objects) + `, ${emotion} mood`;
      setCurrentPrompt(fallback);
    }
  };

  // Asynchronous non-blocking ML inference worker loop
  const lastVideoTimestampRef = useRef<number>(0);
  const isInferringRef = useRef<boolean>(false);
  const inferenceTurnRef = useRef<number>(0);

  const startInferenceLoop = () => {
    const processFrame = async () => {
      if (!isPlayingRef.current) return;

      const video = videoRef.current;
      if (video && video.readyState >= 2 && !isInferringRef.current) {
        isInferringRef.current = true;
        let now = performance.now();
        if (now <= lastVideoTimestampRef.current) {
          now = lastVideoTimestampRef.current + 1;
        }
        lastVideoTimestampRef.current = now;
        const turn = inferenceTurnRef.current++;

        // Interleave hand and face landmarker processing across alternating turns
        if (turn % 2 === 0) {
          if (handLandmarkerRef.current) {
            try {
              const handRes = handLandmarkerRef.current.detectForVideo(video, now);
              latestHandResultRef.current = handRes;
            } catch (e) {}
          }
        } else {
          if (faceLandmarkerRef.current) {
            try {
              const faceRes = faceLandmarkerRef.current.detectForVideo(video, now);
              latestFaceResultRef.current = faceRes;
            } catch (e) {}
          }
        }

        // Object Detection (throttled every ~350ms)
        if (objectModelRef.current && now - lastObjDetectTimeRef.current > 350) {
          lastObjDetectTimeRef.current = now;
          try {
            const preds = await objectModelRef.current.detect(video);
            latestPredictionsRef.current = preds;
          } catch (e) {}
        }

        isInferringRef.current = false;
      }

      if (isPlayingRef.current) {
        setTimeout(processFrame, 16);
      }
    };

    processFrame();
  };

  // High performance RAF render loop (60 FPS Pure Drawing)
  const runDetection = () => {
    if (!isPlayingRef.current || !videoRef.current || !canvasRef.current) return;
    
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const isLightMode = themeRef.current === 'light';
    const now = performance.now();

    if (video.readyState >= 2 && ctx) {
      if (canvas.width !== video.videoWidth) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }

      // --- SMOOTH CANVAS DRAWING AT 60 FPS ---
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const predictions = latestPredictionsRef.current;
      const detectedClasses = new Set<string>();

      // Update Object Bounding Boxes with LERP
      const newSmoothedBoxes = new Map<string, SmoothedBox>();
      const unassignedPredictions = [...predictions];

      smoothedBoxesRef.current.forEach((box, id) => {
        let closestIdx = -1;
        let minDist = Infinity;
        unassignedPredictions.forEach((pred, idx) => {
          if (pred.class === box.class) {
            const [px, py, pw, ph] = pred.bbox;
            const dist = Math.hypot(px + pw/2 - (box.x + box.width/2), py + ph/2 - (box.y + box.height/2));
            if (dist < 150 && dist < minDist) {
              minDist = dist;
              closestIdx = idx;
            }
          }
        });

        if (closestIdx !== -1) {
          const pred = unassignedPredictions[closestIdx];
          const [px, py, pw, ph] = pred.bbox;
          const lerp = 0.22;
          box.x += (px - box.x) * lerp;
          box.y += (py - box.y) * lerp;
          box.width += (pw - box.width) * lerp;
          box.height += (ph - box.height) * lerp;
          box.opacity = Math.min(1, box.opacity + 0.1);
          box.score = pred.score;
          
          const targetLabelX = box.x + box.width + 12;
          const targetLabelY = box.y - 12;
          box.labelX += (targetLabelX - box.labelX) * lerp;
          box.labelY += (targetLabelY - box.labelY) * lerp;

          newSmoothedBoxes.set(id, box);
          unassignedPredictions.splice(closestIdx, 1);
          detectedClasses.add(box.class);
        } else {
          box.opacity -= 0.08;
          if (box.opacity > 0) {
            newSmoothedBoxes.set(id, box);
            detectedClasses.add(box.class);
          }
        }
      });

      unassignedPredictions.forEach((pred) => {
        const id = Math.random().toString(36).substring(7);
        const [x, y, width, height] = pred.bbox;
        newSmoothedBoxes.set(id, {
          x, y, width, height, class: pred.class, score: pred.score, opacity: 0,
          labelX: x + width + 20, labelY: y - 20
        });
        detectedClasses.add(pred.class);
      });

      smoothedBoxesRef.current = newSmoothedBoxes;

      // Draw Object Bounding Boxes
      smoothedBoxesRef.current.forEach((box) => {
        const { x, y, width, height, opacity, labelX, labelY } = box;
        const text = `${box.class} (${Math.round(box.score * 100)}%)`;

        const strokeColor = isLightMode ? `rgba(15, 23, 42, ${opacity * 0.9})` : `rgba(255, 255, 255, ${opacity * 0.85})`;
        const crosshairColor = isLightMode ? `rgba(37, 99, 235, ${opacity * 0.7})` : `rgba(255, 255, 255, ${opacity * 0.4})`;

        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 1.5;

        const cornerLength = Math.min(16, width / 4, height / 4);
        ctx.beginPath();
        ctx.moveTo(x, y + cornerLength);
        ctx.lineTo(x, y);
        ctx.lineTo(x + cornerLength, y);
        ctx.moveTo(x + width - cornerLength, y);
        ctx.lineTo(x + width, y);
        ctx.lineTo(x + width, y + cornerLength);
        ctx.moveTo(x + width, y + height - cornerLength);
        ctx.lineTo(x + width, y + height);
        ctx.lineTo(x + width - cornerLength, y + height);
        ctx.moveTo(x + cornerLength, y + height);
        ctx.lineTo(x, y + height);
        ctx.lineTo(x, y + height - cornerLength);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(x + width / 2 - 4, y + height / 2);
        ctx.lineTo(x + width / 2 + 4, y + height / 2);
        ctx.moveTo(x + width / 2, y + height / 2 - 4);
        ctx.lineTo(x + width / 2, y + height / 2 + 4);
        ctx.strokeStyle = crosshairColor;
        ctx.stroke();

        ctx.font = '600 10px monospace';
        const textWidth = ctx.measureText(text).width;
        ctx.fillStyle = isLightMode ? `rgba(15, 23, 42, ${opacity * 0.95})` : `rgba(0, 0, 0, ${opacity * 0.75})`;
        ctx.fillRect(labelX, labelY, textWidth + 8, 16);
        ctx.fillStyle = '#ffffff';
        ctx.fillText(text.toUpperCase(), labelX + 4, labelY + 12);
      });

      // --- DRAW HAND TRACKING & DETECT EMOTE GESTURES (60 FPS LERP SMOOTHED) ---
      const handResult = latestHandResultRef.current;
      let detectedGesture = { gesture: 'none', symbol: '', label: '' };
      let handCount = 0;

      if (handResult && handResult.landmarks && handResult.landmarks.length > 0) {
        handCount = handResult.landmarks.length;

        // Initialize or adjust smoothed hand landmark arrays
        while (smoothedHandLandmarksRef.current.length < handCount) {
          smoothedHandLandmarksRef.current.push([]);
        }
        if (smoothedHandLandmarksRef.current.length > handCount) {
          smoothedHandLandmarksRef.current.length = handCount;
        }

        handResult.landmarks.forEach((rawLandmarks: any[], hIdx: number) => {
          let smoothed = smoothedHandLandmarksRef.current[hIdx];
          if (!smoothed || smoothed.length !== rawLandmarks.length) {
            smoothedHandLandmarksRef.current[hIdx] = rawLandmarks.map(p => ({ x: p.x, y: p.y, z: p.z }));
            smoothed = smoothedHandLandmarksRef.current[hIdx];
          } else {
            const lerpFactor = 0.35; // buttery smooth 60 FPS interpolation
            for (let i = 0; i < rawLandmarks.length; i++) {
              smoothed[i].x += (rawLandmarks[i].x - smoothed[i].x) * lerpFactor;
              smoothed[i].y += (rawLandmarks[i].y - smoothed[i].y) * lerpFactor;
              smoothed[i].z += (rawLandmarks[i].z - smoothed[i].z) * lerpFactor;
            }
          }

          // Classify Hand Gesture using smoothed landmarks
          const gestureRes = classifyHandGesture(smoothed);
          if (gestureRes.gesture !== 'none') {
            detectedGesture = gestureRes;
          }

          // Laser Air Canvas Trail for Pointing Gesture 👆
          if (gestureRes.gesture === 'pointing' && smoothed[8]) {
            laserTrailRef.current.push({
              x: smoothed[8].x * canvas.width,
              y: smoothed[8].y * canvas.height,
              time: now
            });
            if (Math.random() > 0.4) {
              spawnParticleBurst(smoothed[8].x * canvas.width, smoothed[8].y * canvas.height, '✨', 2);
            }
          }

          // Pinch Plasma Lightning Arc 👌
          if (gestureRes.gesture === 'ok' && smoothed[4] && smoothed[8]) {
            const tx = smoothed[4].x * canvas.width;
            const ty = smoothed[4].y * canvas.height;
            const ix = smoothed[8].x * canvas.width;
            const iy = smoothed[8].y * canvas.height;
            const mx = (tx + ix) / 2;
            const my = (ty + iy) / 2;

            ctx.save();
            ctx.strokeStyle = 'rgba(56, 189, 248, 0.4)';
            ctx.lineWidth = 8;
            ctx.beginPath();
            ctx.moveTo(tx, ty);
            ctx.lineTo(mx + (Math.random() - 0.5) * 10, my + (Math.random() - 0.5) * 10);
            ctx.lineTo(ix, iy);
            ctx.stroke();

            ctx.strokeStyle = '#38bdf8';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.moveTo(tx, ty);
            ctx.lineTo(mx + (Math.random() - 0.5) * 10, my + (Math.random() - 0.5) * 10);
            ctx.lineTo(ix, iy);
            ctx.stroke();

            ctx.fillStyle = '#60a5fa';
            ctx.beginPath();
            ctx.arc(mx, my, 7 + Math.sin(now / 100) * 3, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }

          // --- ADVANCED ARTISTIC HAND RENDERING ENGINE ---
          const style = handStyleRef.current || 'cyberpunk';
          const handPalette = {
            cyberpunk: {
              stroke: 'rgba(6, 182, 212, 0.95)',
              glow: 'rgba(236, 72, 153, 0.85)',
              fill: 'rgba(6, 182, 212, 0.12)',
              jointTip: '#ec4899',
              jointBase: '#06b6d4',
              accent: '#f43f5e',
              text: '#38bdf8'
            },
            hologram: {
              stroke: 'rgba(56, 189, 248, 0.95)',
              glow: 'rgba(14, 165, 233, 0.7)',
              fill: 'rgba(56, 189, 248, 0.15)',
              jointTip: '#38bdf8',
              jointBase: '#818cf8',
              accent: '#a855f7',
              text: '#38bdf8'
            },
            astral: {
              stroke: 'rgba(251, 191, 36, 0.95)',
              glow: 'rgba(245, 158, 11, 0.8)',
              fill: 'rgba(251, 191, 36, 0.14)',
              jointTip: '#f59e0b',
              jointBase: '#fbbf24',
              accent: '#ef4444',
              text: '#facc15'
            },
            emerald: {
              stroke: 'rgba(16, 185, 129, 0.95)',
              glow: 'rgba(52, 211, 153, 0.8)',
              fill: 'rgba(16, 185, 129, 0.14)',
              jointTip: '#34d399',
              jointBase: '#10b981',
              accent: '#14b8a6',
              text: '#6ee7b7'
            }
          }[style] || {
            stroke: 'rgba(6, 182, 212, 0.95)',
            glow: 'rgba(236, 72, 153, 0.85)',
            fill: 'rgba(6, 182, 212, 0.12)',
            jointTip: '#ec4899',
            jointBase: '#06b6d4',
            accent: '#f43f5e',
            text: '#38bdf8'
          };

          // 1. Draw Translucent Energy Palm Shield
          const palmIndices = [0, 1, 5, 9, 13, 17];
          ctx.save();
          ctx.beginPath();
          palmIndices.forEach((idx, i) => {
            const px = smoothed[idx].x * canvas.width;
            const py = smoothed[idx].y * canvas.height;
            if (i === 0) ctx.moveTo(px, py);
            else ctx.lineTo(px, py);
          });
          ctx.closePath();
          ctx.fillStyle = handPalette.fill;
          ctx.fill();
          ctx.strokeStyle = handPalette.glow;
          ctx.lineWidth = 1.5;
          ctx.stroke();
          ctx.restore();

          // 2. Draw Glowing Hand Skeleton Connections
          const connections = [
            [0, 1], [1, 2], [2, 3], [3, 4], // Thumb
            [0, 5], [5, 6], [6, 7], [7, 8], // Index
            [5, 9], [9, 10], [10, 11], [11, 12], // Middle
            [9, 13], [13, 14], [14, 15], [15, 16], // Ring
            [13, 17], [17, 18], [18, 19], [19, 20], [0, 17] // Pinky & Palm
          ];

          ctx.save();
          // Outer glow cable
          ctx.strokeStyle = handPalette.glow;
          ctx.lineWidth = 5;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.beginPath();
          connections.forEach(([start, end]) => {
            const p1 = smoothed[start];
            const p2 = smoothed[end];
            ctx.moveTo(p1.x * canvas.width, p1.y * canvas.height);
            ctx.lineTo(p2.x * canvas.width, p2.y * canvas.height);
          });
          ctx.stroke();

          // Crisp inner core cable
          ctx.strokeStyle = handPalette.stroke;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          connections.forEach(([start, end]) => {
            const p1 = smoothed[start];
            const p2 = smoothed[end];
            ctx.moveTo(p1.x * canvas.width, p1.y * canvas.height);
            ctx.lineTo(p2.x * canvas.width, p2.y * canvas.height);
          });
          ctx.stroke();
          ctx.restore();

          // 3. Draw Joint Nodes & Target Reticles
          ctx.save();
          smoothed.forEach((pt: any, idx: number) => {
            const px = pt.x * canvas.width;
            const py = pt.y * canvas.height;
            const isFingertip = [4, 8, 12, 16, 20].includes(idx);

            if (isFingertip) {
              ctx.fillStyle = handPalette.jointTip;
              ctx.beginPath();
              ctx.arc(px, py, 6, 0, Math.PI * 2);
              ctx.fill();

              ctx.strokeStyle = handPalette.accent;
              ctx.lineWidth = 1.5;
              ctx.beginPath();
              ctx.arc(px, py, 11 + Math.sin(now / 120 + idx) * 3, 0, Math.PI * 2);
              ctx.stroke();

              // Special Index Tip (8) Crosshair Target Lock
              if (idx === 8) {
                ctx.strokeStyle = handPalette.text;
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.moveTo(px - 12, py); ctx.lineTo(px - 6, py);
                ctx.moveTo(px + 6, py); ctx.lineTo(px + 12, py);
                ctx.moveTo(px, py - 12); ctx.lineTo(px, py - 6);
                ctx.moveTo(px, py + 6); ctx.lineTo(px, py + 12);
                ctx.stroke();
              }
            } else if (idx === 0) {
              ctx.fillStyle = handPalette.jointBase;
              ctx.beginPath();
              ctx.arc(px, py, 8, 0, Math.PI * 2);
              ctx.fill();

              ctx.strokeStyle = handPalette.stroke;
              ctx.lineWidth = 2;
              ctx.beginPath();
              ctx.arc(px, py, 18 + Math.sin(now / 150) * 4, 0, Math.PI * 2);
              ctx.stroke();
            } else {
              ctx.fillStyle = handPalette.jointBase;
              ctx.beginPath();
              ctx.arc(px, py, 3.5, 0, Math.PI * 2);
              ctx.fill();
            }
          });

          // 4. Floating Hand Gesture Telemetry Badge
          const wristX = smoothed[0].x * canvas.width;
          const wristY = smoothed[0].y * canvas.height;
          const badgeY = wristY + 36 > canvas.height - 20 ? wristY - 36 : wristY + 36;

          const badgeText = `${detectedGesture.symbol || '✋'} ${detectedGesture.label || 'HAND TRACKED'}`;
          ctx.font = 'bold 11px system-ui, sans-serif';
          const textWidth = ctx.measureText(badgeText).width;
          const padX = 10;
          const padY = 5;

          ctx.fillStyle = isLightMode ? 'rgba(255, 255, 255, 0.9)' : 'rgba(9, 13, 22, 0.88)';
          ctx.strokeStyle = handPalette.stroke;
          ctx.lineWidth = 1.5;

          ctx.beginPath();
          ctx.roundRect(wristX - textWidth / 2 - padX, badgeY - 10, textWidth + padX * 2, 22, 8);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = isLightMode ? '#0f172a' : '#ffffff';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(badgeText, wristX, badgeY + 1);

          ctx.restore();

          // Trigger Particle Explosions & Sound Flourishes on Gesture Change
          if (detectedGesture.gesture !== 'none') {
            const palmX = smoothed[9].x * canvas.width;
            const palmY = smoothed[9].y * canvas.height;

            if (now - lastGestureTriggerTimeRef.current > 650) {
              lastGestureTriggerTimeRef.current = now;
              spawnParticleBurst(palmX, palmY, detectedGesture.symbol, 28);
              
              if (proceduralEngineRef.current) {
                proceduralEngineRef.current.triggerGestureFlourish(detectedGesture.gesture, smoothed[9].x);
              }
              setLastSurpriseEmote(detectedGesture.symbol);
            }
          }
        });

        // Two-Hand Energy Electro Bridge
        if (smoothedHandLandmarksRef.current.length >= 2) {
          const h1 = smoothedHandLandmarksRef.current[0][9];
          const h2 = smoothedHandLandmarksRef.current[1][9];
          if (h1 && h2) {
            const x1 = h1.x * canvas.width;
            const y1 = h1.y * canvas.height;
            const x2 = h2.x * canvas.width;
            const y2 = h2.y * canvas.height;

            ctx.save();
            ctx.strokeStyle = isLightMode ? 'rgba(99, 102, 241, 0.85)' : 'rgba(56, 189, 248, 0.9)';
            ctx.lineWidth = 3;
            ctx.setLineDash([8, 6]);
            ctx.beginPath();
            ctx.moveTo(x1, y1);
            ctx.lineTo(x2, y2);
            ctx.stroke();

            const midX = (x1 + x2) / 2;
            const midY = (y1 + y2) / 2;
            ctx.fillStyle = '#a855f7';
            ctx.beginPath();
            ctx.arc(midX, midY, 10 + Math.sin(now / 100) * 4, 0, Math.PI * 2);
            ctx.fill();
            ctx.restore();
          }
        }
      } else {
        smoothedHandLandmarksRef.current = [];
      }

      setActiveGesture(detectedGesture);

      // --- RENDER PARTICLES PHYSICS ENGINE ---
      const activeParticles: VisualParticle[] = [];
      particlesRef.current.forEach((p) => {
        p.x += p.vx;
        p.y += p.vy;
        p.vy += 0.1; // gravity
        p.life += 1;
        p.alpha = Math.max(0, 1 - p.life / p.maxLife);

        if (p.life < p.maxLife) {
          activeParticles.push(p);

          ctx.save();
          ctx.globalAlpha = p.alpha;
          if (p.symbol) {
            ctx.font = `${p.size}px sans-serif`;
            ctx.fillText(p.symbol, p.x, p.y);
          } else {
            ctx.fillStyle = p.color;
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.size / 2, 0, Math.PI * 2);
            ctx.fill();
          }
          ctx.restore();
        }
      });
      particlesRef.current = activeParticles;

      // --- FACE MESH & AFFECTIVE EMOTION CALCULATIONS ---
      const classesArray = Array.from(detectedClasses).sort();
      let currentEmotion = "neutral";
      let currentBlendshapes = { smile: 0, frown: 0, mouthOpen: 0, browRaise: 0, eyeBlink: 0, pucker: 0 };
      const faceResult = latestFaceResultRef.current;
      
      if (faceResult) {
        if (faceCanvasRef.current && faceResult.faceLandmarks && faceResult.faceLandmarks.length > 0) {
          const fCanvas = faceCanvasRef.current;
          const fCtx = fCanvas.getContext('2d');
          if (fCtx) {
            fCtx.clearRect(0, 0, fCanvas.width, fCanvas.height);
            const time = now / 1500;
            const rawFace = faceResult.faceLandmarks[0];

            if (!smoothedFaceLandmarksRef.current || smoothedFaceLandmarksRef.current.length !== rawFace.length) {
              smoothedFaceLandmarksRef.current = rawFace.map((p: any) => ({ x: p.x, y: p.y, z: p.z }));
            } else {
              const faceLerp = 0.3;
              for (let i = 0; i < rawFace.length; i++) {
                smoothedFaceLandmarksRef.current[i].x += (rawFace[i].x - smoothedFaceLandmarksRef.current[i].x) * faceLerp;
                smoothedFaceLandmarksRef.current[i].y += (rawFace[i].y - smoothedFaceLandmarksRef.current[i].y) * faceLerp;
                smoothedFaceLandmarksRef.current[i].z += (rawFace[i].z - smoothedFaceLandmarksRef.current[i].z) * faceLerp;
              }
            }

            const facePts = smoothedFaceLandmarksRef.current;
            let minX = video.videoWidth, maxX = 0, minY = video.videoHeight, maxY = 0;
            for (const pt of facePts) {
              const px = pt.x * video.videoWidth;
              const py = pt.y * video.videoHeight;
              if (px < minX) minX = px;
              if (px > maxX) maxX = px;
              if (py < minY) minY = py;
              if (py > maxY) maxY = py;
            }
            const faceWidth = maxX - minX || 1;
            const faceHeight = maxY - minY || 1;
            const centerX = minX + faceWidth / 2;
            const centerY = minY + faceHeight / 2;
            
            const scanY = minY + ((Math.sin(time) + 1) / 2) * faceHeight;
            const scale = Math.min(fCanvas.width / faceWidth, fCanvas.height / faceHeight) * 0.75;

            // --- RENDER FACE AR OVERLAY ON PRIMARY CANVAS ---
            const currentAR = arFilterModeRef.current;
            if (currentAR !== 'none' && facePts.length > 359) {
              if (currentAR === 'cyber_visor' && facePts[130] && facePts[359]) {
                const lx = facePts[130].x * canvas.width;
                const ly = facePts[130].y * canvas.height;
                const rx = facePts[359].x * canvas.width;
                const ry = facePts[359].y * canvas.height;

                ctx.save();
                ctx.strokeStyle = '#38bdf8';
                ctx.fillStyle = 'rgba(56, 189, 248, 0.2)';
                ctx.lineWidth = 3;

                ctx.beginPath();
                ctx.moveTo(lx - 18, ly - 14);
                ctx.lineTo(rx + 18, ry - 14);
                ctx.lineTo(rx + 14, ry + 16);
                ctx.lineTo(lx - 14, ly + 16);
                ctx.closePath();
                ctx.fill();
                ctx.stroke();

                const midX = (lx + rx) / 2;
                const midY = (ly + ry) / 2;
                ctx.strokeStyle = '#e879f9';
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                ctx.arc(midX, midY, 6, 0, Math.PI * 2);
                ctx.stroke();
                ctx.restore();
              } else if (currentAR === 'neon_halo' && facePts[10]) {
                const hx = facePts[10].x * canvas.width;
                const hy = facePts[10].y * canvas.height - 35;
                ctx.save();
                ctx.strokeStyle = 'rgba(251, 191, 36, 0.4)';
                ctx.lineWidth = 9;
                ctx.beginPath();
                ctx.ellipse(hx, hy + Math.sin(now / 200) * 4, 45, 12, 0, 0, Math.PI * 2);
                ctx.stroke();

                ctx.strokeStyle = '#fbbf24';
                ctx.lineWidth = 3;
                ctx.beginPath();
                ctx.ellipse(hx, hy + Math.sin(now / 200) * 4, 45, 12, 0, 0, Math.PI * 2);
                ctx.stroke();
                ctx.restore();
              } else if (currentAR === 'sparkle_aura' && facePts[10] && facePts[152]) {
                const topY = facePts[10].y * canvas.height;
                const botY = facePts[152].y * canvas.height;
                const faceMidX = facePts[10].x * canvas.width;
                const faceMidY = (topY + botY) / 2;
                const radius = Math.abs(botY - topY) * 0.65;

                ctx.save();
                for (let i = 0; i < 6; i++) {
                  const angle = (now / 400) + (i * Math.PI / 3);
                  const px = faceMidX + Math.cos(angle) * radius;
                  const py = faceMidY + Math.sin(angle) * (radius * 0.7);
                  ctx.fillStyle = i % 2 === 0 ? '#38bdf8' : '#e879f9';
                  ctx.shadowColor = '#c084fc';
                  ctx.shadowBlur = 10;
                  ctx.beginPath();
                  ctx.arc(px, py, 4, 0, Math.PI * 2);
                  ctx.fill();
                }
                ctx.restore();
              }
            }

            for (const pt of facePts) {
              const px = pt.x * video.videoWidth;
              const py = pt.y * video.videoHeight;
              
              const dist = Math.abs(py - scanY) / faceHeight;
              const opacity = Math.max(0.2, 1.0 - dist * 3.5); 
              
              fCtx.fillStyle = isLightMode 
                ? `rgba(15, 23, 42, ${opacity})`
                : `rgba(255, 255, 255, ${opacity})`;
              fCtx.beginPath();
              
              const drawX = fCanvas.width/2 + (px - centerX) * scale;
              const drawY = fCanvas.height/2 + (py - centerY) * scale;
              
              fCtx.arc(drawX, drawY, 1.4, 0, 2 * Math.PI);
              fCtx.fill();
            }
          }
        }

        if (faceResult.faceBlendshapes && faceResult.faceBlendshapes.length > 0) {
          const blendshapes = faceResult.faceBlendshapes[0].categories;
          const getScore = (name: string) => blendshapes.find((b: any) => b.categoryName === name)?.score || 0;
          
          currentBlendshapes.smile = (getScore('mouthSmileLeft') + getScore('mouthSmileRight')) / 2;
          currentBlendshapes.frown = Math.min(1, (getScore('mouthFrownLeft') + getScore('mouthFrownRight') + getScore('mouthRollLower')) * 5);
          currentBlendshapes.mouthOpen = getScore('jawOpen');
          currentBlendshapes.browRaise = (getScore('browInnerUp') + getScore('browOuterUpLeft') + getScore('browOuterUpRight')) / 3;
          currentBlendshapes.eyeBlink = (getScore('eyeBlinkLeft') + getScore('eyeBlinkRight')) / 2;
          currentBlendshapes.pucker = getScore('mouthPucker');

          // Expression Trigger: Eye Wink Sparkle Fireworks
          const leftBlink = getScore('eyeBlinkLeft');
          const rightBlink = getScore('eyeBlinkRight');
          if (((leftBlink > 0.65 && rightBlink < 0.35) || (rightBlink > 0.65 && leftBlink < 0.35)) && smoothedFaceLandmarksRef.current.length > 263) {
            if (now - lastWinkTimeRef.current > 600) {
              lastWinkTimeRef.current = now;
              const eyePt = leftBlink > 0.65 ? smoothedFaceLandmarksRef.current[33] : smoothedFaceLandmarksRef.current[263];
              if (eyePt) {
                const ex = eyePt.x * canvas.width;
                const ey = eyePt.y * canvas.height;
                spawnParticleBurst(ex, ey, '✨', 22);
                if (proceduralEngineRef.current) {
                  proceduralEngineRef.current.triggerWinkChime(eyePt.x);
                }
              }
            }
          }

          // Expression Trigger: Mouth Cannon Note Emitter
          if (currentBlendshapes.mouthOpen > 0.45 && smoothedFaceLandmarksRef.current[13]) {
            if (now - lastMouthCannonTimeRef.current > 200) {
              lastMouthCannonTimeRef.current = now;
              const mx = smoothedFaceLandmarksRef.current[13].x * canvas.width;
              const my = smoothedFaceLandmarksRef.current[13].y * canvas.height;
              const symbols = ['🎶', '🎵', '✨', '⭐', '💫'];
              const sym = symbols[Math.floor(Math.random() * symbols.length)];
              spawnParticleBurst(mx, my, sym, 3);
            }
          }
          
          const surpriseScore = (getScore('jawOpen') + getScore('browInnerUp')) / 2;
          const angerScore = (getScore('browDownLeft') + getScore('browDownRight') + getScore('mouthPressLeft')) / 3;
          const fearScore = ((getScore('jawOpen') + getScore('browInnerUp') + getScore('mouthStretchLeft') + getScore('mouthStretchRight')) / 4) * 0.6;
          const disgustScore = Math.min(1, (getScore('noseSneerLeft') + getScore('noseSneerRight') + getScore('mouthUpperUpLeft') + getScore('mouthUpperUpRight')) * 4);
          
          const emotions = [
            { name: 'happy', score: currentBlendshapes.smile },
            { name: 'sadness', score: currentBlendshapes.frown },
            { name: 'surprised', score: surpriseScore },
            { name: 'angry', score: angerScore },
            { name: 'fear', score: fearScore },
            { name: 'disgust', score: disgustScore }
          ];
          
          const maxEmotion = emotions.reduce((max, e) => e.score > max.score ? e : max, emotions[0]);
          if (maxEmotion.score > 0.2) {
            currentEmotion = maxEmotion.name;
          }
        }
      }

      if (now - lastStateUpdateTimeRef.current > 120) {
        const smoothingFactor = 0.2;
        const smoothed = smoothedBlendshapesRef.current;
        smoothed.smile += (currentBlendshapes.smile - smoothed.smile) * smoothingFactor;
        smoothed.frown += (currentBlendshapes.frown - smoothed.frown) * smoothingFactor;
        smoothed.mouthOpen += (currentBlendshapes.mouthOpen - smoothed.mouthOpen) * smoothingFactor;
        smoothed.browRaise += (currentBlendshapes.browRaise - smoothed.browRaise) * smoothingFactor;
        smoothed.eyeBlink += (currentBlendshapes.eyeBlink - smoothed.eyeBlink) * smoothingFactor;
        smoothed.pucker += (currentBlendshapes.pucker - smoothed.pucker) * smoothingFactor;

        setConsoleState({
          emotion: currentEmotion,
          objects: classesArray,
          blendshapes: { ...smoothed },
          handsDetected: handCount
        });
        lastStateUpdateTimeRef.current = now;
      }

      const stateString = `${classesArray.join(',')}|${currentEmotion}|${detectedGesture.gesture}`;
      
      if (stateString !== pendingStateRef.current) {
        pendingStateRef.current = stateString;
        
        if (vibeTimeoutRef.current) {
          clearTimeout(vibeTimeoutRef.current);
        }
        
        vibeTimeoutRef.current = setTimeout(async () => {
          if (stateString !== lastStateRef.current) {
            lastStateRef.current = stateString;
            await fetchGeminiVibe(classesArray, currentEmotion, detectedGesture.gesture);
          }
        }, 2000);
      }
    }
    
    if (isPlayingRef.current) {
      detectLoopRef.current = requestAnimationFrame(runDetection);
    }
  };

  const startSession = async () => {
    if (!isModelLoaded) return;
    
    try {
      setErrorMsg(null);
      setStatus('Accessing Camera...');
      
      let stream = streamRef.current;
      if (!stream) {
        try {
          stream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
              width: { ideal: 640 }, 
              height: { ideal: 480 },
              frameRate: { ideal: 30, max: 60 },
              facingMode: 'user'
            } 
          });
          streamRef.current = stream;
          if (videoRef.current) {
            videoRef.current.srcObject = stream;
            await videoRef.current.play().catch(e => console.error("Video play error:", e));
          }
          setIsCameraActive(true);
        } catch (camErr: any) {
          console.error("Camera access error:", camErr);
          setStatus('Camera Error');
          setErrorMsg('Camera access was denied or unavailable. Please grant camera permissions in your browser settings and refresh.');
          return;
        }
      }

      if (!isPlayingRef.current) {
        isPlayingRef.current = true;
        detectLoopRef.current = requestAnimationFrame(runDetection);
        startInferenceLoop();
      }

      if (proceduralEngineRef.current) {
        proceduralEngineRef.current.setMuted(isMuted);
        proceduralEngineRef.current.start();
      }

      setStatus('Active & Synthesizing');
      setIsPlaying(true);
      setCurrentPrompt("minimalist ambient drone, quiet");

    } catch (err: any) {
      console.error("Setup Error:", err);
      setStatus('Setup Error');
      setErrorMsg(err.message || 'An error occurred during startup.');
      stopSession(false);
    }
  };

  const stopSession = (closeCamera: boolean = true) => {
    setIsPlaying(false);
    if (vibeTimeoutRef.current) {
      clearTimeout(vibeTimeoutRef.current);
      vibeTimeoutRef.current = null;
    }
    pendingStateRef.current = null;
    
    setStatus('Ready');

    if (proceduralEngineRef.current) {
      proceduralEngineRef.current.stop();
    }
    
    setConsoleState({
      emotion: 'neutral',
      objects: [],
      blendshapes: { smile: 0, frown: 0, mouthOpen: 0, browRaise: 0, eyeBlink: 0, pucker: 0 },
      handsDetected: 0
    });
    smoothedBlendshapesRef.current = { smile: 0, frown: 0, mouthOpen: 0, browRaise: 0, eyeBlink: 0, pucker: 0 };
    smoothedBoxesRef.current.clear();
    latestPredictionsRef.current = [];
    latestFaceResultRef.current = null;
    latestHandResultRef.current = null;

    if (closeCamera) {
      isPlayingRef.current = false;
      setCurrentPrompt('Waiting for camera feed...');
      
      if (detectLoopRef.current) {
        cancelAnimationFrame(detectLoopRef.current);
        detectLoopRef.current = null;
      }

      if (streamRef.current) {
        streamRef.current.getTracks().forEach(track => track.stop());
        streamRef.current = null;
        setIsCameraActive(false);
      }
    }
  };

  const isLightMode = theme === 'light';

  return (
    <div className={`min-h-[100dvh] w-full flex flex-col font-mono relative transition-colors duration-500 overflow-x-hidden ${
      isLightMode ? 'bg-slate-100 text-slate-900' : 'bg-zinc-950 text-white'
    }`}>
      
      {/* 1. TOP HEADER NAVIGATION BAR */}
      <header className={`w-full shrink-0 border-b z-30 px-4 py-3 sticky top-0 backdrop-blur-md transition-colors ${
        isLightMode ? 'bg-white/90 border-slate-200 shadow-sm' : 'bg-black/70 border-white/10'
      }`}>
        <div className="max-w-7xl mx-auto flex items-center justify-between gap-3">
          
          {/* Logo & Artist Title */}
          <div className="flex items-center gap-3">
            <div className="flex flex-col">
              <div className="flex items-center gap-2">
                <h1 className="text-xl font-black tracking-tighter">VISION_SYNC</h1>
                <span className={`text-[9px] font-bold px-1.5 py-0.5 rounded border uppercase tracking-widest ${
                  isLightMode ? 'bg-indigo-100 border-indigo-300 text-indigo-700' : 'bg-indigo-500/20 border-indigo-400/40 text-indigo-300'
                }`}>
                  ART ENGINE
                </span>
              </div>
              <p className={`text-[10px] font-mono uppercase tracking-wider ${isLightMode ? 'text-slate-500' : 'text-white/60'}`}>
                ARTWORK BY <span className="font-bold text-indigo-600 dark:text-indigo-400">AALIYAN</span>
              </p>
            </div>
          </div>

          {/* System Control Actions */}
          <div className="flex items-center gap-2 sm:gap-3">
            
            {/* Start / Stop Toggle Button */}
            <button
              onClick={() => { playHoverSound(); isCameraActive ? stopSession(true) : startSession(); }}
              disabled={!isModelLoaded}
              className={`flex items-center gap-2 px-4 py-2 rounded text-xs font-bold uppercase tracking-wider transition-all duration-200 border shadow-sm ${
                isCameraActive 
                  ? 'bg-red-500/10 text-red-600 border-red-500 hover:bg-red-500/20 dark:text-red-400' 
                  : isLightMode
                  ? 'bg-slate-900 text-white border-slate-900 hover:bg-slate-800'
                  : 'bg-indigo-600 text-white border-indigo-500 hover:bg-indigo-500 shadow-[0_0_15px_rgba(79,70,229,0.4)]'
              } disabled:opacity-50 disabled:cursor-not-allowed`}
            >
              {!isModelLoaded ? (
                <><Loader2 className="w-4 h-4 animate-spin" /><span className="hidden sm:inline">LOADING AI...</span></>
              ) : isCameraActive ? (
                <><Square className="w-4 h-4 fill-current" /><span>STOP SYSTEM</span></>
              ) : (
                <><Play className="w-4 h-4 fill-current" /><span>START SYSTEM</span></>
              )}
            </button>

            {/* Mute Audio Toggle */}
            <button
              onClick={toggleMute}
              className={`p-2 rounded border transition-colors ${
                isLightMode 
                  ? 'bg-slate-100 border-slate-200 text-slate-700 hover:bg-slate-200' 
                  : 'bg-white/10 border-white/10 text-white/80 hover:bg-white/20'
              }`}
              title={isMuted ? 'Unmute Audio' : 'Mute Audio'}
            >
              {isMuted ? <VolumeX className="w-4 h-4 text-red-500" /> : <Volume2 className="w-4 h-4 text-emerald-500" />}
            </button>

            {/* Theme Switcher Toggle */}
            <button 
              onClick={toggleTheme}
              className={`p-2 rounded border transition-colors ${
                isLightMode 
                  ? 'bg-slate-100 border-slate-200 text-slate-700 hover:bg-slate-200' 
                  : 'bg-white/10 border-white/10 text-white/80 hover:bg-white/20'
              }`}
              title={isLightMode ? 'Switch to Dark Mode' : 'Switch to Light Mode'}
            >
              {isLightMode ? <Moon className="w-4 h-4 text-slate-800" /> : <Sun className="w-4 h-4 text-amber-300" />}
            </button>

            {/* Guide & Instructions Toggle */}
            <button 
              onClick={() => { playHoverSound(); setIsGuideOpen(true); }}
              className={`flex items-center gap-1.5 px-3 py-2 rounded text-xs font-bold border transition-colors ${
                isLightMode 
                  ? 'bg-indigo-50 border-indigo-200 text-indigo-700 hover:bg-indigo-100' 
                  : 'bg-indigo-500/20 border-indigo-500/30 text-indigo-300 hover:bg-indigo-500/30'
              }`}
              title="How to Use Guide"
            >
              <HelpCircle className="w-4 h-4 text-indigo-500" />
              <span className="hidden sm:inline">GUIDE</span>
            </button>

            {/* Info Dialog Toggle */}
            <button 
              onClick={() => { playHoverSound(); setIsInfoOpen(true); }}
              className={`p-2 rounded border transition-colors ${
                isLightMode 
                  ? 'bg-slate-100 border-slate-200 text-slate-700 hover:bg-slate-200' 
                  : 'bg-white/10 border-white/10 text-white/80 hover:bg-white/20'
              }`}
              title="About Artwork"
            >
              <Info className="w-4 h-4" />
            </button>

          </div>
        </div>
      </header>

      {/* SYSTEM REQUIREMENTS RECOMMENDED NOTICE BANNER */}
      {showRequirementBanner && (
        <div className={`w-full shrink-0 z-20 px-4 py-2 border-b text-xs flex items-center justify-between gap-3 shadow-inner ${
          isLightMode 
            ? 'bg-amber-500/10 border-amber-500/30 text-amber-950' 
            : 'bg-amber-500/15 border-amber-500/30 text-amber-200'
        }`}>
          <div className="max-w-7xl mx-auto w-full flex items-center justify-between gap-3">
            <div className="flex items-center gap-2 text-[11px] sm:text-xs">
              <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0" />
              <p className="font-medium leading-tight">
                <strong className="uppercase font-bold tracking-wider text-amber-600 dark:text-amber-400">Recommended Hardware & Speed:</strong> For best 60 FPS performance in Air Drawing, Gesture AI & Web Audio, a <span className="underline font-bold">High-Performance Desktop / Laptop PC</span> and <span className="underline font-bold">Good Internet Connection</span> are strongly recommended!
              </p>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <div className="hidden md:flex items-center gap-2 text-[10px] font-bold uppercase tracking-wider border border-amber-500/30 px-2 py-0.5 rounded bg-amber-500/10">
                <Laptop className="w-3.5 h-3.5 text-amber-500" /> Desktop PC
                <span>•</span>
                <Wifi className="w-3.5 h-3.5 text-amber-500" /> Fast Internet
              </div>
              <button
                onClick={() => setShowRequirementBanner(false)}
                className="p-1 rounded hover:bg-amber-500/20 text-amber-800 dark:text-amber-300 transition-colors"
                title="Dismiss Notice"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 2. MAIN APPLICATION CONTENT AREA */}
      <main className="flex-1 max-w-7xl w-full mx-auto p-4 sm:p-6 flex flex-col lg:flex-row gap-6 overflow-hidden">
        
        {/* LEFT COLUMN: PRIMARY CAMERA ART STAGE (UNBLOCKED) */}
        <section className="flex-1 flex flex-col gap-4 min-w-0">
          
          {/* CAMERA STAGE CONTAINER */}
          <div className={`relative w-full aspect-[4/3] sm:aspect-video rounded-2xl overflow-hidden border shadow-2xl flex items-center justify-center transition-colors ${
            isLightMode 
              ? 'bg-slate-200 border-slate-300 shadow-slate-200/50' 
              : 'bg-black border-white/20 shadow-[0_0_40px_rgba(0,0,0,0.8)]'
          }`}>
            
            {/* Video Feed */}
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className={`w-full h-full object-cover transition-opacity duration-300 ${isCameraActive ? 'opacity-100' : 'opacity-0'}`}
            />
            
            {/* Canvas Overlay for Object Bounding Boxes, Facial Mesh, Hand Tracking & Particle Explosions */}
            <canvas
              ref={canvasRef}
              className={`absolute inset-0 w-full h-full object-cover pointer-events-none transition-opacity duration-300 z-10 ${isCameraActive ? 'opacity-100' : 'opacity-0'}`}
            />

            {/* Offline Camera Placeholder */}
            {!isCameraActive && (
              <div className={`absolute inset-0 flex flex-col items-center justify-center p-6 text-center z-10 ${
                isLightMode ? 'text-slate-600 bg-slate-100/90' : 'text-white/60 bg-zinc-950/90'
              }`}>
                <div className={`p-4 rounded-full border mb-3 ${
                  isLightMode ? 'bg-indigo-50 border-indigo-200 text-indigo-600' : 'bg-indigo-500/10 border-indigo-500/20 text-indigo-400'
                }`}>
                  <Camera className="w-8 h-8 animate-pulse" />
                </div>
                <h3 className="text-sm font-bold uppercase tracking-widest mb-1">CAMERA FEED OFFLINE</h3>
                <p className="text-xs max-w-sm opacity-80 mb-3">
                  Click <strong>START SYSTEM</strong> to activate live computer vision, hand gesture emotes, facial expression tracking, and generative music synthesis.
                </p>

                {/* HIGH PERFORMANCE DEVICE & INTERNET RECOMMENDATION NOTICE */}
                <div className={`mb-4 p-3 rounded-xl border text-[11px] max-w-sm text-left flex items-start gap-2.5 shadow-sm ${
                  isLightMode ? 'bg-amber-50 border-amber-300 text-amber-950' : 'bg-amber-950/50 border-amber-500/40 text-amber-200'
                }`}>
                  <AlertTriangle className="w-4 h-4 text-amber-500 shrink-0 mt-0.5" />
                  <div>
                    <span className="font-bold uppercase tracking-wider block text-[10px] text-amber-600 dark:text-amber-400">
                      ⚡ Hardware & Connection Notice
                    </span>
                    <p className="opacity-90 leading-snug">
                      A <strong>High-Performance Desktop / Laptop PC</strong> and a <strong>Good Internet Connection</strong> are recommended for 60 FPS real-time MediaPipe AI & Web Audio processing.
                    </p>
                  </div>
                </div>

                <button
                  onClick={() => { playHoverSound(); startSession(); }}
                  disabled={!isModelLoaded}
                  className={`px-6 py-2.5 rounded text-xs font-bold uppercase tracking-wider border transition-all ${
                    isLightMode 
                      ? 'bg-indigo-600 text-white border-indigo-700 hover:bg-indigo-700' 
                      : 'bg-indigo-600 text-white border-indigo-500 hover:bg-indigo-500'
                  } disabled:opacity-50`}
                >
                  Start System
                </button>
              </div>
            )}

            {/* Stage HUD Badges (Minimalist & Non-blocking) */}
            <div className="absolute top-3 left-3 right-3 flex items-center justify-between gap-2 z-20 pointer-events-none">
              {/* Status Chip */}
              <div className={`px-2.5 py-1 rounded text-[10px] font-bold uppercase tracking-wider backdrop-blur-md border flex items-center gap-1.5 shadow-sm ${
                isLightMode ? 'bg-white/80 border-slate-200 text-slate-800' : 'bg-black/60 border-white/20 text-white/90'
              }`}>
                <div className={`w-2 h-2 rounded-full ${
                  isCameraActive ? 'bg-emerald-500 animate-pulse' : 'bg-slate-400'
                }`} />
                <span>{status}</span>
              </div>

              {/* Active Emote Banner (Surprise Gesture Detection) */}
              {isCameraActive && activeGesture.gesture !== 'none' && (
                <motion.div 
                  initial={{ scale: 0.8, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  className={`px-3 py-1 rounded-full text-xs font-black uppercase tracking-wider backdrop-blur-md border flex items-center gap-2 shadow-lg animate-bounce ${
                    isLightMode ? 'bg-amber-100/90 border-amber-300 text-amber-900' : 'bg-amber-500/20 border-amber-400/50 text-amber-300'
                  }`}
                >
                  <span className="text-base">{activeGesture.symbol}</span>
                  <span>{activeGesture.label}</span>
                </motion.div>
              )}

              {/* Mood Badge Chip */}
              {isCameraActive && (
                <div className={`px-2.5 py-1 rounded text-[10px] font-bold uppercase tracking-wider backdrop-blur-md border flex items-center gap-1.5 shadow-sm capitalize ${
                  isLightMode ? 'bg-indigo-50/90 border-indigo-200 text-indigo-800' : 'bg-indigo-950/70 border-indigo-500/30 text-indigo-300'
                }`}>
                  <Activity className="w-3 h-3 text-indigo-500" />
                  <span>Mood: {consoleState.emotion}</span>
                </div>
              )}
            </div>

            {/* Bottom Floating Prompt & Art Reflection Banner */}
            <div className="absolute bottom-3 left-3 right-3 z-20 pointer-events-none">
              <div className={`p-3 rounded-xl backdrop-blur-md border shadow-lg flex items-center gap-3 ${
                isLightMode ? 'bg-white/90 border-slate-200 text-slate-900' : 'bg-black/75 border-white/20 text-white'
              }`}>
                <div className="p-1.5 rounded bg-indigo-500/20 text-indigo-500 shrink-0">
                  <Music className="w-4 h-4" />
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className={`text-[9px] font-bold uppercase tracking-widest block ${isLightMode ? 'text-slate-400' : 'text-white/50'}`}>
                      GENERATIVE SOUNDSCAPE VIBE
                    </span>
                    <span className="text-[9px] text-indigo-500 font-bold truncate">{artQuote}</span>
                  </div>
                  <p className="text-xs font-bold truncate tracking-wide mt-0.5">
                    {currentPrompt}
                  </p>
                </div>
              </div>
            </div>

          </div>

          {/* Interactive AR Filter Mode Selector & Hand Gesture Bar */}
          <div className="flex flex-col gap-2">
            {/* AR Filter Modes */}
            <div className={`p-3 rounded-xl border flex flex-wrap items-center justify-between gap-2 text-xs ${
              isLightMode ? 'bg-white border-slate-200' : 'bg-zinc-900/80 border-white/10'
            }`}>
              <div className="flex items-center gap-2">
                <Sparkles className="w-4 h-4 text-amber-400 animate-spin" />
                <span className={`text-[10px] font-bold uppercase tracking-wider ${isLightMode ? 'text-slate-500' : 'text-white/60'}`}>
                  Face AR Overlays:
                </span>
              </div>
              <div className="flex items-center gap-1.5 flex-wrap text-[11px] font-semibold">
                {[
                  { id: 'cyber_visor', label: '🕶️ Cyber Visor' },
                  { id: 'neon_halo', label: '👑 Neon Halo' },
                  { id: 'sparkle_aura', label: '✨ Sparkle Aura' },
                  { id: 'none', label: '🎭 Off' },
                ].map((item) => {
                  const isActive = arFilterMode === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => { playHoverSound(); setArFilterMode(item.id as any); }}
                      className={`px-2.5 py-1 rounded-lg border transition-all duration-200 ${
                        isActive
                          ? 'bg-indigo-600 text-white border-indigo-400 font-bold shadow-md'
                          : isLightMode
                          ? 'bg-slate-100 border-slate-200 text-slate-700 hover:bg-slate-200'
                          : 'bg-white/5 border-white/10 text-white/80 hover:bg-white/10'
                      }`}
                    >
                      {item.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Interactive Hand Rendering Engine Studio & Snapshot Export */}
            <div className={`p-3.5 rounded-xl border flex flex-wrap items-center justify-between gap-3 text-xs ${
              isLightMode ? 'bg-white border-slate-200' : 'bg-zinc-900/80 border-white/10'
            }`}>
              <div className="flex items-center gap-2">
                <Hand className="w-4 h-4 text-indigo-500 shrink-0" />
                <span className="font-bold uppercase tracking-wider text-[11px]">Hand Engine Theme:</span>
              </div>

              {/* Hand Style Theme Selection */}
              <div className="flex items-center gap-1.5 flex-wrap">
                {[
                  { id: 'cyberpunk', label: '⚡ Cyberpunk Neon' },
                  { id: 'hologram', label: '🔮 Hologram Blue' },
                  { id: 'astral', label: '👑 Astral Gold' },
                  { id: 'emerald', label: '🌿 Matrix Emerald' },
                ].map((p) => {
                  const isActive = handStyle === p.id;
                  return (
                    <button
                      key={p.id}
                      onClick={() => { playHoverSound(); setHandStyle(p.id as any); }}
                      className={`px-2.5 py-1 rounded-lg border text-[11px] font-bold transition-all flex items-center gap-1 ${
                        isActive
                          ? 'bg-indigo-600 text-white border-indigo-400 shadow-sm'
                          : isLightMode
                          ? 'bg-slate-100 border-slate-200 text-slate-700 hover:bg-slate-200'
                          : 'bg-white/5 border-white/10 text-white/80 hover:bg-white/10'
                      }`}
                    >
                      {p.label}
                    </button>
                  );
                })}
              </div>

              {/* Artwork Snapshot Export */}
              <button
                onClick={captureArtworkSnapshot}
                className="px-3.5 py-1.5 rounded-lg border text-[11px] font-black flex items-center gap-2 bg-gradient-to-r from-indigo-600 to-violet-600 text-white border-indigo-400 hover:from-indigo-500 hover:to-violet-500 shadow-lg transition-all active:scale-95 cursor-pointer"
                title="Capture High-Res Artwork PNG Snapshot"
              >
                <Aperture className="w-4 h-4 animate-spin-slow" /> Capture Snapshot PNG 📸
              </button>
            </div>

            {/* Live Hand Gesture Legend */}
            <div className={`p-3.5 rounded-xl border flex flex-wrap items-center justify-between gap-2 text-xs ${
              isLightMode ? 'bg-white border-slate-200' : 'bg-zinc-900/80 border-white/10'
            }`}>
              <div className="flex items-center gap-2">
                <span className={`text-[10px] font-bold uppercase tracking-wider flex items-center gap-1.5 ${isLightMode ? 'text-slate-500' : 'text-white/60'}`}>
                  <Hand className="w-3.5 h-3.5 text-indigo-500" />
                  Live Hand Emotes:
                </span>
              </div>
              <div className="flex items-center gap-1.5 flex-wrap text-[11px] font-semibold">
                {[
                  { id: 'peace', symbol: '✌️', label: 'Peace' },
                  { id: 'thumbs_up', symbol: '👍', label: 'Thumbs Up' },
                  { id: 'heart', symbol: '🫶', label: 'Heart' },
                  { id: 'rock', symbol: '🤘', label: 'Rock' },
                  { id: 'ok', symbol: '👌', label: 'Pinch' },
                  { id: 'pointing', symbol: '👆', label: 'Laser' },
                  { id: 'open_palm', symbol: '✋', label: 'Wave' },
                  { id: 'fist', symbol: '✊', label: 'Fist' },
                ].map((item) => {
                  const isActive = activeGesture.gesture === item.id;
                  return (
                    <motion.div
                      key={item.id}
                      animate={{ scale: isActive ? 1.1 : 1 }}
                      transition={{ type: 'spring', stiffness: 400, damping: 20 }}
                      className={`px-2.5 py-1 rounded-lg border transition-all duration-200 flex items-center gap-1 ${
                        isActive 
                          ? 'bg-indigo-600 text-white border-indigo-400 shadow-[0_0_12px_rgba(79,70,229,0.5)] font-black' 
                          : isLightMode 
                          ? 'bg-slate-100 border-slate-200 text-slate-700' 
                          : 'bg-white/5 border-white/10 text-white/80'
                      }`}
                    >
                      <span>{item.symbol}</span>
                      <span>{item.label}</span>
                    </motion.div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Quick Stats Bar */}
          <div className="grid grid-cols-3 gap-3">
            <div className={`p-3 rounded-xl border flex items-center gap-3 ${
              isLightMode ? 'bg-white border-slate-200' : 'bg-zinc-900/80 border-white/10'
            }`}>
              <ScanFace className="w-4 h-4 text-indigo-500 shrink-0" />
              <div className="min-w-0">
                <span className={`text-[9px] uppercase tracking-wider block ${isLightMode ? 'text-slate-500' : 'text-white/50'}`}>Facial Landmarks</span>
                <span className="text-xs font-bold">{isCameraActive ? '468 Mesh Points' : 'Idle'}</span>
              </div>
            </div>

            <div className={`p-3 rounded-xl border flex items-center gap-3 ${
              isLightMode ? 'bg-white border-slate-200' : 'bg-zinc-900/80 border-white/10'
            }`}>
              <Hand className="w-4 h-4 text-indigo-500 shrink-0" />
              <div className="min-w-0">
                <span className={`text-[9px] uppercase tracking-wider block ${isLightMode ? 'text-slate-500' : 'text-white/50'}`}>Hand Tracking</span>
                <span className="text-xs font-bold">{consoleState.handsDetected} Active Hands</span>
              </div>
            </div>

            <div className={`p-3 rounded-xl border flex items-center gap-3 ${
              isLightMode ? 'bg-white border-slate-200' : 'bg-zinc-900/80 border-white/10'
            }`}>
              <Cpu className="w-4 h-4 text-indigo-500 shrink-0" />
              <div className="min-w-0">
                <span className={`text-[9px] uppercase tracking-wider block ${isLightMode ? 'text-slate-500' : 'text-white/50'}`}>Detected Objects</span>
                <span className="text-xs font-bold">{consoleState.objects.length} Entities</span>
              </div>
            </div>
          </div>

        </section>

        {/* RIGHT COLUMN: DOCKED DATA & BIOMETRICS SIDEBAR */}
        <aside className="w-full lg:w-80 shrink-0 flex flex-col gap-4">
          
          {/* Mobile Tab Switcher */}
          <div className="flex lg:hidden rounded-lg p-1 border mb-1 bg-slate-200/50 dark:bg-white/5 border-slate-300 dark:border-white/10">
            <button
              onClick={() => setActiveTab('biometrics')}
              className={`flex-1 py-1.5 text-xs font-bold rounded transition-colors ${
                activeTab === 'biometrics' 
                  ? 'bg-white dark:bg-zinc-800 text-indigo-600 dark:text-indigo-400 shadow-sm' 
                  : 'text-slate-600 dark:text-white/60'
              }`}
            >
              Scan & Affect
            </button>
            <button
              onClick={() => setActiveTab('hand')}
              className={`flex-1 py-1.5 text-xs font-bold rounded transition-colors ${
                activeTab === 'hand' 
                  ? 'bg-white dark:bg-zinc-800 text-indigo-600 dark:text-indigo-400 shadow-sm' 
                  : 'text-slate-600 dark:text-white/60'
              }`}
            >
              Hands & Gestures
            </button>
            <button
              onClick={() => setActiveTab('entities')}
              className={`flex-1 py-1.5 text-xs font-bold rounded transition-colors ${
                activeTab === 'entities' 
                  ? 'bg-white dark:bg-zinc-800 text-indigo-600 dark:text-indigo-400 shadow-sm' 
                  : 'text-slate-600 dark:text-white/60'
              }`}
            >
              Objects ({consoleState.objects.length})
            </button>
          </div>

          {/* 1. BIOMETRIC FACE MESH CANVAS WIDGET */}
          <div className={`p-4 rounded-xl border shadow-lg flex flex-col h-52 transition-colors ${
            !activeTab && 'hidden lg:flex'
          } ${activeTab === 'biometrics' ? 'flex' : 'hidden lg:flex'} ${
            isLightMode ? 'bg-white border-slate-200' : 'bg-zinc-900/90 border-white/10'
          }`}>
            <div className="flex items-center justify-between mb-2 shrink-0">
              <span className="text-[10px] font-bold uppercase tracking-wider flex items-center gap-1.5 text-indigo-500">
                <ScanFace className="w-3.5 h-3.5" />
                Biometric Mesh Scan
              </span>
              <span className={`text-[9px] ${isLightMode ? 'text-slate-400' : 'text-white/40'}`}>468 Points</span>
            </div>

            <div className={`flex-1 w-full rounded border flex items-center justify-center overflow-hidden ${
              isLightMode ? 'bg-slate-50 border-slate-200' : 'bg-black/60 border-white/10'
            }`}>
              <canvas
                ref={faceCanvasRef}
                width={260}
                height={180}
                className={`w-full h-full object-contain transition-opacity ${isCameraActive ? 'opacity-100' : 'opacity-20'}`}
              />
            </div>
          </div>

          {/* 2. AFFECTIVE EMOTION SLIDERS */}
          <div className={`p-4 rounded-xl border shadow-lg flex flex-col gap-3 ${
            activeTab === 'biometrics' ? 'flex' : 'hidden lg:flex'
          } ${isLightMode ? 'bg-white border-slate-200' : 'bg-zinc-900/90 border-white/10'}`}>
            <span className="text-[10px] font-bold uppercase tracking-wider flex items-center gap-1.5 text-indigo-500">
              <Activity className="w-3.5 h-3.5" />
              Affective Expression Engine
            </span>

            <div className="space-y-2">
              {[
                { label: 'Smile', value: consoleState.blendshapes.smile },
                { label: 'Frown', value: consoleState.blendshapes.frown },
                { label: 'Mouth Open', value: consoleState.blendshapes.mouthOpen },
                { label: 'Brow Raise', value: consoleState.blendshapes.browRaise },
                { label: 'Eye Blink', value: consoleState.blendshapes.eyeBlink },
              ].map((item) => (
                <div key={item.label}>
                  <div className="flex justify-between text-[10px] mb-0.5">
                    <span className={`uppercase tracking-wider ${isLightMode ? 'text-slate-500' : 'text-white/60'}`}>{item.label}</span>
                    <span className="font-bold">{isNaN(item.value) ? 0 : (item.value * 100).toFixed(0)}%</span>
                  </div>
                  <div className={`h-1 rounded-full overflow-hidden ${isLightMode ? 'bg-slate-100' : 'bg-white/10'}`}>
                    <motion.div 
                      className="h-full bg-indigo-500 rounded-full"
                      initial={{ width: 0 }}
                      animate={{ width: `${isNaN(item.value) ? 0 : item.value * 100}%` }}
                      transition={{ type: 'spring', bounce: 0, duration: 0.3 }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          {/* 3. DETECTED ENTITIES LIST */}
          <div className={`p-4 rounded-xl border shadow-lg flex flex-col gap-2 ${
            activeTab === 'entities' ? 'flex' : 'hidden lg:flex'
          } ${isLightMode ? 'bg-white border-slate-200' : 'bg-zinc-900/90 border-white/10'}`}>
            <span className="text-[10px] font-bold uppercase tracking-wider flex items-center justify-between text-indigo-500">
              <span className="flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5" />
                Detected Objects
              </span>
              <span className={`text-[9px] ${isLightMode ? 'text-slate-400' : 'text-white/40'}`}>COCO-SSD</span>
            </span>

            {consoleState.objects.length === 0 ? (
              <p className={`text-xs italic py-2 ${isLightMode ? 'text-slate-400' : 'text-white/40'}`}>
                No objects in view. Point camera at cups, books, phones, or plants!
              </p>
            ) : (
              <ul className="space-y-1.5 max-h-36 overflow-y-auto">
                <AnimatePresence>
                  {consoleState.objects.map((obj) => (
                    <motion.li 
                      key={obj}
                      initial={{ opacity: 0, x: -5 }}
                      animate={{ opacity: 1, x: 0 }}
                      exit={{ opacity: 0, x: 5 }}
                      className={`text-xs px-2.5 py-1.5 rounded border flex items-center justify-between font-semibold ${
                        isLightMode ? 'bg-slate-50 border-slate-200 text-slate-800' : 'bg-white/5 border-white/10 text-white/90'
                      }`}
                    >
                      <span className="capitalize">{obj}</span>
                      <span className="text-[10px] text-indigo-500 uppercase font-mono">RESONATING</span>
                    </motion.li>
                  ))}
                </AnimatePresence>
              </ul>
            )}
          </div>

        </aside>
      </main>

      {/* 3. ABOUT ARTWORK INFO MODAL */}
      <AnimatePresence>
        {isInfoOpen && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/60 backdrop-blur-sm">
            <motion.div
              initial={{ scale: 0.9, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.9, opacity: 0 }}
              className={`w-full max-w-lg rounded-2xl border p-6 shadow-2xl relative ${
                isLightMode ? 'bg-white border-slate-200 text-slate-900' : 'bg-zinc-900 border-white/20 text-white'
              }`}
            >
              <button
                onClick={() => setIsInfoOpen(false)}
                className={`absolute top-4 right-4 p-1.5 rounded-full border transition-colors ${
                  isLightMode ? 'bg-slate-100 hover:bg-slate-200 border-slate-200' : 'bg-white/10 hover:bg-white/20 border-white/10'
                }`}
              >
                <X className="w-4 h-4" />
              </button>

              <div className="flex items-center gap-2 mb-3">
                <Sparkles className="w-5 h-5 text-indigo-500" />
                <h2 className="text-lg font-black tracking-tight">ABOUT VISION SYNC</h2>
              </div>

              <div className="space-y-3 text-xs leading-relaxed opacity-90">
                <p>
                  <strong>Vision Sync</strong> is an interactive digital synesthesia artwork created by <strong>Aaliyan</strong>. It translates physical space, hand gestures, and human emotion into real-time ambient music and visual particle effects.
                </p>
                <div className="p-3 rounded-xl border bg-indigo-500/10 border-indigo-500/20 space-y-1">
                  <p className="font-bold text-indigo-600 dark:text-indigo-400 uppercase text-[10px] tracking-wider">Features & Innovations:</p>
                  <ul className="list-disc list-inside space-y-1 text-[11px]">
                    <li><strong>Hand Gesture Emotes:</strong> Make peace signs ✌️, thumbs up 👍, heart hands 🫶, fists ✊, or pointing 👆 to trigger particle bursts & musical flourishes!</li>
                    <li><strong>Affective Facial Expression Tracking:</strong> 468 3D landmark mesh mapping continuously adapts scales & pitch.</li>
                    <li><strong>Physical Entity Resonance:</strong> COCO-SSD neural network detects objects in view (phones, laptops, cups, plants) and maps acoustic timbres.</li>
                    <li><strong>Gemini AI Integration:</strong> Server-side proxy generates live ambient soundscape prompts and artistic reflections.</li>
                  </ul>
                </div>
              </div>

              <div className="mt-5 pt-4 border-t border-slate-200 dark:border-white/10 flex justify-between items-center text-[10px] opacity-70">
                <span>Vision Sync v2.5 • Aaliyan</span>
                <button
                  onClick={() => setIsInfoOpen(false)}
                  className="px-4 py-1.5 rounded font-bold uppercase bg-indigo-600 text-white hover:bg-indigo-700"
                >
                  Close
                </button>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* 4. HOW TO USE QUICK GUIDE MODAL */}
      <AnimatePresence>
        {isGuideOpen && (
          <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/70 backdrop-blur-md">
            <motion.div
              initial={{ scale: 0.9, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.9, opacity: 0 }}
              className={`w-full max-w-2xl max-h-[90vh] overflow-y-auto rounded-2xl border p-6 shadow-2xl relative ${
                isLightMode ? 'bg-white border-slate-200 text-slate-900' : 'bg-zinc-900 border-white/20 text-white'
              }`}
            >
              <button
                onClick={() => setIsGuideOpen(false)}
                className={`absolute top-4 right-4 p-1.5 rounded-full border transition-colors ${
                  isLightMode ? 'bg-slate-100 hover:bg-slate-200 border-slate-200' : 'bg-white/10 hover:bg-white/20 border-white/10'
                }`}
              >
                <X className="w-4 h-4" />
              </button>

              <div className="flex items-center gap-2 mb-4">
                <HelpCircle className="w-6 h-6 text-indigo-500" />
                <div>
                  <h2 className="text-xl font-black tracking-tight uppercase">How to Use Vision Sync</h2>
                  <p className={`text-xs ${isLightMode ? 'text-slate-500' : 'text-white/60'}`}>Quick Start & Interactive Gestures Guide</p>
                </div>
              </div>

              <div className="space-y-4 text-xs leading-relaxed">
                {/* RECOMMENDED SYSTEM REQUIREMENTS CARD */}
                <div className={`p-4 rounded-xl border flex items-start gap-3 shadow-sm ${
                  isLightMode ? 'bg-amber-50 border-amber-300 text-amber-950' : 'bg-amber-950/50 border-amber-500/40 text-amber-200'
                }`}>
                  <AlertTriangle className="w-5 h-5 text-amber-500 shrink-0 mt-0.5" />
                  <div className="space-y-1">
                    <h3 className="font-bold uppercase tracking-wider text-amber-600 dark:text-amber-400 text-xs">
                      ⚡ Strongly Recommended System Setup
                    </h3>
                    <p className="opacity-90 leading-relaxed text-[11px]">
                      For silky-smooth 60 FPS performance, lag-free mid-air drawing, and real-time Web Audio music synthesis, we highly recommend using a <strong>High-Performance Desktop or Laptop Computer</strong> with a strong CPU/GPU and a <strong>Good, High-Speed Internet Connection</strong>.
                    </p>
                    <div className="flex flex-wrap gap-2 pt-1 text-[10px] font-bold uppercase tracking-wider">
                      <span className="px-2 py-0.5 rounded border border-amber-500/40 bg-amber-500/10 flex items-center gap-1">
                        <Laptop className="w-3 h-3 text-amber-500" /> Desktop / Laptop PC
                      </span>
                      <span className="px-2 py-0.5 rounded border border-amber-500/40 bg-amber-500/10 flex items-center gap-1">
                        <Wifi className="w-3 h-3 text-amber-500" /> High-Speed Internet
                      </span>
                      <span className="px-2 py-0.5 rounded border border-amber-500/40 bg-amber-500/10 flex items-center gap-1">
                        <Monitor className="w-3 h-3 text-amber-500" /> Chrome / Edge Browser
                      </span>
                    </div>
                  </div>
                </div>

                {/* Step 1 */}
                <div className={`p-3.5 rounded-xl border flex items-start gap-3 ${
                  isLightMode ? 'bg-slate-50 border-slate-200' : 'bg-white/5 border-white/10'
                }`}>
                  <div className="p-2 rounded-lg bg-indigo-600 text-white font-black text-sm shrink-0">01</div>
                  <div>
                    <h3 className="font-bold uppercase tracking-wider text-indigo-600 dark:text-indigo-400 mb-0.5">Activate Live Vision AI & Audio</h3>
                    <p className="opacity-90">
                      Click the <strong>START SYSTEM</strong> button in the top right header. Grant web camera permissions when prompted. The AI vision models (COCO-SSD, MediaPipe Face & Hand Landmarkers) will initialize automatically.
                    </p>
                  </div>
                </div>

                {/* Step 2 */}
                <div className={`p-3.5 rounded-xl border flex items-start gap-3 ${
                  isLightMode ? 'bg-slate-50 border-slate-200' : 'bg-white/5 border-white/10'
                }`}>
                  <div className="p-2 rounded-lg bg-indigo-600 text-white font-black text-sm shrink-0">02</div>
                  <div>
                    <h3 className="font-bold uppercase tracking-wider text-indigo-600 dark:text-indigo-400 mb-1">Perform Hand Gesture Emotes</h3>
                    <p className="opacity-90 mb-2">
                      Hold your hand in front of the camera and pose these gestures to trigger particle explosions & musical flourishes:
                    </p>
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                      <div className="p-2 rounded border bg-indigo-500/10 border-indigo-500/20">
                        <span className="font-bold text-xs block">✌️ Peace</span>
                        <span className="text-[10px] opacity-80">Harmonic chime arpeggio</span>
                      </div>
                      <div className="p-2 rounded border bg-indigo-500/10 border-indigo-500/20">
                        <span className="font-bold text-xs block">👍 Thumbs Up</span>
                        <span className="text-[10px] opacity-80">Victory synth chord</span>
                      </div>
                      <div className="p-2 rounded border bg-indigo-500/10 border-indigo-500/20">
                        <span className="font-bold text-xs block">🫶 Heart</span>
                        <span className="text-[10px] opacity-80">Warm octave swell</span>
                      </div>
                      <div className="p-2 rounded border bg-indigo-500/10 border-indigo-500/20">
                        <span className="font-bold text-xs block">🤘 Rock</span>
                        <span className="text-[10px] opacity-80">Metal synth lead riff</span>
                      </div>
                      <div className="p-2 rounded border bg-indigo-500/10 border-indigo-500/20">
                        <span className="font-bold text-xs block">👌 Pinch</span>
                        <span className="text-[10px] opacity-80">Plasma lightning & theremin</span>
                      </div>
                      <div className="p-2 rounded border bg-indigo-500/10 border-indigo-500/20">
                        <span className="font-bold text-xs block">👆 Laser Finger</span>
                        <span className="text-[10px] opacity-80">Orbital Particle Constellations</span>
                      </div>
                      <div className="p-2 rounded border bg-indigo-500/10 border-indigo-500/20">
                        <span className="font-bold text-xs block">✊ Fist</span>
                        <span className="text-[10px] opacity-80">Sub-bass power drop</span>
                      </div>
                      <div className="p-2 rounded border bg-indigo-500/10 border-indigo-500/20">
                        <span className="font-bold text-xs block">✋ Wave</span>
                        <span className="text-[10px] opacity-80">Reverb wash & sparkle</span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Step 3 */}
                <div className={`p-3.5 rounded-xl border flex items-start gap-3 ${
                  isLightMode ? 'bg-slate-50 border-slate-200' : 'bg-white/5 border-white/10'
                }`}>
                  <div className="p-2 rounded-lg bg-indigo-600 text-white font-black text-sm shrink-0">03</div>
                  <div>
                    <h3 className="font-bold uppercase tracking-wider text-indigo-600 dark:text-indigo-400 mb-0.5">Show Objects for Audio Resonance</h3>
                    <p className="opacity-90">
                      Hold physical objects into view! Phones 📱 trigger cyberpunk synthwave, coffee cups ☕ trigger chill jazz, books 📚 trigger classical piano, and plants 🪴 trigger ethereal flute nature tones.
                    </p>
                  </div>
                </div>

                {/* Step 4 */}
                <div className={`p-3.5 rounded-xl border flex items-start gap-3 ${
                  isLightMode ? 'bg-slate-50 border-slate-200' : 'bg-white/5 border-white/10'
                }`}>
                  <div className="p-2 rounded-lg bg-indigo-600 text-white font-black text-sm shrink-0">04</div>
                  <div>
                    <h3 className="font-bold uppercase tracking-wider text-indigo-600 dark:text-indigo-400 mb-0.5">Facial Micro-Expressions & Audio Pitch</h3>
                    <p className="opacity-90">
                      The 468-point 3D biometric facial mesh tracks your emotions. Smile 😀 to raise octaves, frown 🙁 to introduce minor scales, and open your mouth 😮 for ambient drone harmonics!
                    </p>
                  </div>
                </div>
              </div>

              <div className="mt-5 pt-4 border-t border-slate-200 dark:border-white/10 flex justify-between items-center text-[10px] opacity-80">
                <span>Tip: Click anywhere on the screen to enable browser Web Audio.</span>
                <button
                  onClick={() => setIsGuideOpen(false)}
                  className="px-5 py-2 rounded font-bold uppercase bg-indigo-600 text-white hover:bg-indigo-700 shadow-md"
                >
                  Got It, Let's Go!
                </button>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>

      {/* ERROR ALERT TOAST */}
      <AnimatePresence>
        {errorMsg && (
          <motion.div
            initial={{ y: 50, opacity: 0 }}
            animate={{ y: 0, opacity: 1 }}
            exit={{ y: 50, opacity: 0 }}
            className="fixed bottom-4 left-4 right-4 sm:left-auto sm:right-4 z-50 max-w-md p-4 rounded-xl bg-red-600 text-white border border-red-400 shadow-2xl flex items-start gap-3"
          >
            <Zap className="w-5 h-5 shrink-0 mt-0.5" />
            <div className="flex-1 text-xs">
              <p className="font-bold uppercase tracking-wider mb-0.5">System Alert</p>
              <p>{errorMsg}</p>
            </div>
            <button onClick={() => setErrorMsg(null)} className="p-1 hover:bg-white/20 rounded">
              <X className="w-4 h-4" />
            </button>
          </motion.div>
        )}
      </AnimatePresence>

    </div>
  );
}
