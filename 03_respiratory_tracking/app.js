import {
  FilesetResolver,
  PoseLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18";

// ============================================================
// 1. Signal Processing Utilities (Resample, Detrend, Filter, FFT)
// ============================================================

function linearResample(tArr, vArr, targetFs) {
  const duration = tArr[tArr.length - 1] - tArr[0];
  const n = Math.max(Math.floor(duration * targetFs), 10);
  const tOut = new Float64Array(n);
  const vOut = new Float64Array(n);
  const t0 = tArr[0];
  const step = duration / (n - 1);
  let j = 0;
  for (let i = 0; i < n; i++) {
    const t = t0 + i * step;
    tOut[i] = t;
    while (j < tArr.length - 2 && tArr[j + 1] < t) j++;
    const dt = tArr[j + 1] - tArr[j];
    const alpha = dt > 0 ? (t - tArr[j]) / dt : 0;
    vOut[i] = vArr[j] + alpha * (vArr[j + 1] - vArr[j]);
  }
  return { tOut, vOut };
}

function linearDetrend(arr) {
  const n = arr.length;
  let sumX = 0, sumY = 0, sumXX = 0, sumXY = 0;
  for (let i = 0; i < n; i++) {
    sumX += i;
    sumY += arr[i];
    sumXX += i * i;
    sumXY += i * arr[i];
  }
  const denom = n * sumXX - sumX * sumX;
  const slope = denom !== 0 ? (n * sumXY - sumX * sumY) / denom : 0;
  const intercept = (sumY - slope * sumX) / n;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = arr[i] - (slope * i + intercept);
  }
  return out;
}

// Biquad Butterworth coefficients (lowpass & highpass)
function biquadLowpass(fc, fs) {
  const w0 = (2 * Math.PI * fc) / fs;
  const cosW0 = Math.cos(w0);
  const alpha = Math.sin(w0) / Math.SQRT2;
  const a0 = 1 + alpha;
  return {
    b0: (1 - cosW0) / 2 / a0,
    b1: (1 - cosW0) / a0,
    b2: (1 - cosW0) / 2 / a0,
    a1: (-2 * cosW0) / a0,
    a2: (1 - alpha) / a0,
  };
}

function biquadHighpass(fc, fs) {
  const w0 = (2 * Math.PI * fc) / fs;
  const cosW0 = Math.cos(w0);
  const alpha = Math.sin(w0) / Math.SQRT2;
  const a0 = 1 + alpha;
  return {
    b0: (1 + cosW0) / 2 / a0,
    b1: -(1 + cosW0) / a0,
    b2: (1 + cosW0) / 2 / a0,
    a1: (-2 * cosW0) / a0,
    a2: (1 - alpha) / a0,
  };
}

function applyBiquad(arr, c) {
  const out = new Float64Array(arr.length);
  const dcGain = (c.b0 + c.b1 + c.b2) / (1 + c.a1 + c.a2);
  let x1 = arr[0], x2 = arr[0];
  let y1 = arr[0] * dcGain, y2 = arr[0] * dcGain;
  for (let i = 0; i < arr.length; i++) {
    const x0 = arr[i];
    const y0 = c.b0 * x0 + c.b1 * x1 + c.b2 * x2 - c.a1 * y1 - c.a2 * y2;
    out[i] = y0;
    x2 = x1; x1 = x0;
    y2 = y1; y1 = y0;
  }
  return out;
}

function filtfiltBiquad(arr, c) {
  const pad = Math.min(36, arr.length - 1);
  const padded = new Float64Array(arr.length + 2 * pad);
  for (let i = 0; i < pad; i++) padded[i] = 2 * arr[0] - arr[pad - i];
  for (let i = 0; i < arr.length; i++) padded[pad + i] = arr[i];
  for (let i = 0; i < pad; i++) padded[pad + arr.length + i] = 2 * arr[arr.length - 1] - arr[arr.length - 2 - i];

  const fwd = applyBiquad(padded, c);
  fwd.reverse();
  const bwd = applyBiquad(fwd, c);
  bwd.reverse();
  return bwd.slice(pad, pad + arr.length);
}

function movingAverage(arr, winSize = 5) {
  const out = new Float64Array(arr.length);
  const half = Math.floor(winSize / 2);
  for (let i = 0; i < arr.length; i++) {
    let sum = 0, cnt = 0;
    for (let k = -half; k <= half; k++) {
      const idx = i + k;
      if (idx >= 0 && idx < arr.length) {
        sum += arr[idx];
        cnt++;
      }
    }
    out[i] = sum / cnt;
  }
  return out;
}

function stdDev(arr) {
  if (arr.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < arr.length; i++) sum += arr[i];
  const mean = sum / arr.length;
  let sq = 0;
  for (let i = 0; i < arr.length; i++) {
    const d = arr[i] - mean;
    sq += d * d;
  }
  return Math.sqrt(sq / arr.length);
}

function findPeaks(arr, minDist, minProminence) {
  const candidates = [];
  for (let i = 1; i < arr.length - 1; i++) {
    if (arr[i] > arr[i - 1] && arr[i] >= arr[i + 1]) {
      // Check local prominence within +/- minDist window
      const leftStart = Math.max(0, i - minDist);
      const rightEnd = Math.min(arr.length - 1, i + minDist);
      let leftMin = arr[i], rightMin = arr[i];
      for (let k = leftStart; k < i; k++) if (arr[k] < leftMin) leftMin = arr[k];
      for (let k = i + 1; k <= rightEnd; k++) if (arr[k] < rightMin) rightMin = arr[k];
      const prom = arr[i] - Math.max(leftMin, rightMin);
      if (prom >= minProminence) {
        candidates.push({ idx: i, val: arr[i] });
      }
    }
  }
  // Enforce minimum distance keeping taller peaks
  candidates.sort((a, b) => b.val - a.val);
  const selected = [];
  for (const c of candidates) {
    if (selected.every((s) => Math.abs(s - c.idx) >= minDist)) {
      selected.push(c.idx);
    }
  }
  selected.sort((a, b) => a - b);
  return selected;
}

// Radix-2 FFT magnitude for real input (zero-padded to power of 2)
function dominantFreqFFT(arr, fs, fMin, fMax) {
  const N = 2048;
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  const M = Math.min(arr.length, N);
  for (let i = 0; i < M; i++) {
    const hamming = 0.54 - 0.46 * Math.cos((2 * Math.PI * i) / (M - 1));
    re[i] = arr[i] * hamming;
  }

  // Bit-reversal permutation
  for (let i = 1, j = 0; i < N; i++) {
    let bit = N >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }

  for (let len = 2; len <= N; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < N; i += len) {
      let wRe = 1, wIm = 0;
      for (let j = 0; j < len / 2; j++) {
        const uRe = re[i + j], uIm = im[i + j];
        const vRe = re[i + j + len / 2] * wRe - im[i + j + len / 2] * wIm;
        const vIm = re[i + j + len / 2] * wIm + im[i + j + len / 2] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + len / 2] = uRe - vRe;
        im[i + j + len / 2] = uIm - vIm;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }

  let bestFreq = null;
  let bestMag = -1;
  for (let k = 1; k < N / 2; k++) {
    const f = (k * fs) / N;
    if (f >= fMin && f <= fMax) {
      const mag = Math.hypot(re[k], im[k]);
      if (mag > bestMag) {
        bestMag = mag;
        bestFreq = f;
      }
    }
  }
  return bestFreq;
}

class SignalProcessor {
  constructor(windowSec = 30.0, targetFs = 15.0, minReadySec = 12.0, minSignalStd = 0.006) {
    this.windowSec = windowSec;
    this.targetFs = targetFs;
    this.minReadySec = minReadySec;
    this.minSignalStd = minSignalStd;
    this.timestamps = [];
    this.values = [];
    this.totalBreaths = 0;
    this.lastCountedPeakTime = -1;
    this.hp = biquadHighpass(0.1, targetFs);
    this.lp = biquadLowpass(0.7, targetFs);
  }

  setNoiseFloor(minStd) {
    this.minSignalStd = minStd;
  }

  reset() {
    this.timestamps = [];
    this.values = [];
    this.totalBreaths = 0;
    this.lastCountedPeakTime = -1;
  }

  addSample(tSec, val) {
    this.timestamps.push(tSec);
    this.values.push(val);
    while (this.timestamps.length > 0 && tSec - this.timestamps[0] > this.windowSec) {
      this.timestamps.shift();
      this.values.shift();
    }
  }

  analyze() {
    if (this.timestamps.length < 10) return null;
    const duration = this.timestamps[this.timestamps.length - 1] - this.timestamps[0];
    if (duration < 2.0) return null;

    const { tOut, vOut } = linearResample(this.timestamps, this.values, this.targetFs);
    const rawDetrended = linearDetrend(vOut);

    let filtered;
    if (rawDetrended.length > 30) {
      const hpOut = filtfiltBiquad(rawDetrended, this.hp);
      const bpOut = filtfiltBiquad(hpOut, this.lp);
      filtered = movingAverage(bpOut, 5);
    } else {
      filtered = rawDetrended.slice();
    }

    const ready = duration >= this.minReadySec;
    const sigStd = stdDev(filtered);
    const recentN = Math.min(filtered.length, Math.floor(this.targetFs * 6));
    const recentStd = recentN > 5 ? stdDev(filtered.slice(filtered.length - recentN)) : sigStd;
    const hasBreathing = ready && sigStd >= this.minSignalStd && recentStd >= this.minSignalStd;

    let bpmPeaks = null;
    let bpmFft = null;
    let peakIndices = [];

    if (hasBreathing) {
      const minDist = Math.floor(this.targetFs * 1.4);
      const prominence = Math.max(sigStd * 0.75, this.minSignalStd * 1.1);
      peakIndices = findPeaks(filtered, minDist, prominence);

      if (peakIndices.length >= 2) {
        const intervals = [];
        for (let i = 1; i < peakIndices.length; i++) {
          intervals.push(tOut[peakIndices[i]] - tOut[peakIndices[i - 1]]);
        }
        intervals.sort((a, b) => a - b);
        const medianInt = intervals[Math.floor(intervals.length / 2)];
        if (medianInt > 0) bpmPeaks = 60.0 / medianInt;

        const stableCutoff = tOut[tOut.length - 1] - 0.8;
        for (const idx of peakIndices) {
          const pt = tOut[idx];
          if (pt <= stableCutoff && pt > this.lastCountedPeakTime + 1.2) {
            this.totalBreaths += 1;
            this.lastCountedPeakTime = pt;
          }
        }
      }

      const domF = dominantFreqFFT(filtered, this.targetFs, 0.1, 0.7);
      if (domF !== null) bpmFft = domF * 60.0;
    }

    return {
      rawDetrended,
      filtered,
      peakIndices,
      bpmPeaks,
      bpmFft,
      duration,
      ready,
      hasBreathing,
      recentStd,
      minStd: this.minSignalStd,
      totalBreaths: this.totalBreaths,
    };
  }
}

// ============================================================
// 2. Classical Optical Flow Tracker (OpenCV.js)
// ============================================================

class ClassicalTracker {
  constructor() {
    this.faceCascade = null;
    this.cascadeLoaded = false;
    this.prevGray = null;
    this.ptsLeft = null;
    this.ptsRight = null;
    this.roiLeft = null;
    this.roiRight = null;
    this.accumulatedY = 0;
    this.lastDetectAttempt = 0;
  }

  async initCascade() {
    if (this.cascadeLoaded || typeof cv === "undefined" || !cv.CascadeClassifier) return;
    try {
      const resp = await fetch("./models/haarcascade_frontalface_default.xml");
      if (!resp.ok) return;
      const buf = new Uint8Array(await resp.arrayBuffer());
      try {
        cv.FS_createDataFile("/", "haarcascade_frontalface_default.xml", buf, true, false, false);
      } catch (_) {
        // File may already exist in virtual FS
      }
      this.faceCascade = new cv.CascadeClassifier();
      this.cascadeLoaded = this.faceCascade.load("haarcascade_frontalface_default.xml");
    } catch (err) {
      console.warn("Haar cascade load failed, fallback ROI enabled:", err);
    }
  }

  reset() {
    if (this.prevGray) { this.prevGray.delete(); this.prevGray = null; }
    if (this.ptsLeft) { this.ptsLeft.delete(); this.ptsLeft = null; }
    if (this.ptsRight) { this.ptsRight.delete(); this.ptsRight = null; }
    this.roiLeft = null;
    this.roiRight = null;
    this.accumulatedY = 0;
    this.lastDetectAttempt = 0;
  }

  preprocessGray(rgbaMat) {
    const gray = new cv.Mat();
    const eq = new cv.Mat();
    const blurred = new cv.Mat();
    cv.cvtColor(rgbaMat, gray, cv.COLOR_RGBA2GRAY);
    try {
      const clahe = new cv.CLAHE(2.0, new cv.Size(8, 8));
      clahe.apply(gray, eq);
      clahe.delete();
    } catch (_) {
      cv.equalizeHist(gray, eq);
    }
    cv.GaussianBlur(eq, blurred, new cv.Size(5, 5), 0);
    gray.delete();
    eq.delete();
    return blurred;
  }

  sampleFeatures(gray, roi) {
    const mask = cv.Mat.zeros(gray.rows, gray.cols, cv.CV_8UC1);
    const pt1 = new cv.Point(roi.x, roi.y);
    const pt2 = new cv.Point(roi.x + roi.w, roi.y + roi.h);
    cv.rectangle(mask, pt1, pt2, new cv.Scalar(255), -1);
    const corners = new cv.Mat();
    cv.goodFeaturesToTrack(gray, corners, 25, 0.05, 6, mask);
    mask.delete();
    if (corners.rows < 4) {
      corners.delete();
      return null;
    }
    return corners;
  }

  detectShoulderRois(gray) {
    if (!this.cascadeLoaded || !this.faceCascade) return false;
    const now = performance.now();
    if (now - this.lastDetectAttempt < 350) return false;
    this.lastDetectAttempt = now;

    const hImg = gray.rows;
    const wImg = gray.cols;

    // Downscale 2x untuk Haar Cascade agar cepat & tidak membekukan browser
    const small = new cv.Mat();
    cv.resize(gray, small, new cv.Size(Math.floor(wImg / 2), Math.floor(hImg / 2)));
    const faces = new cv.RectVector();
    this.faceCascade.detectMultiScale(small, faces, 1.15, 4, 0, new cv.Size(35, 35));
    small.delete();
    if (faces.size() === 0) {
      faces.delete();
      return false;
    }

    let best = faces.get(0);
    for (let i = 1; i < faces.size(); i++) {
      const f = faces.get(i);
      if (f.width * f.height > best.width * best.height) best = f;
    }
    const fx = best.x * 2, fy = best.y * 2, fw = best.width * 2, fh = best.height * 2;
    faces.delete();

    const y1 = Math.min(hImg - 20, Math.floor(fy + 1.0 * fh));
    const y2 = Math.min(hImg, Math.floor(fy + 1.55 * fh));
    const rw = Math.floor(0.65 * fw);
    const lx1 = Math.max(0, Math.floor(fx - 0.45 * fw));
    const lx2 = Math.min(wImg, lx1 + rw);
    const rx2 = Math.min(wImg, Math.floor(fx + 1.45 * fw));
    const rx1 = Math.max(0, rx2 - rw);

    if (y2 - y1 < 20 || lx2 - lx1 < 20 || rx2 - rx1 < 20) return false;

    this.roiLeft = { x: lx1, y: y1, w: lx2 - lx1, h: y2 - y1 };
    this.roiRight = { x: rx1, y: y1, w: rx2 - rx1, h: y2 - y1 };
    this.ptsLeft = this.sampleFeatures(gray, this.roiLeft);
    this.ptsRight = this.sampleFeatures(gray, this.roiRight);
    return this.ptsLeft !== null || this.ptsRight !== null;
  }

  trackRoi(prevGray, currGray, ptsMat) {
    if (!ptsMat || ptsMat.rows === 0) return { nextPts: null, delta: null };
    const nextPts = new cv.Mat();
    const status = new cv.Mat();
    const err = new cv.Mat();
    cv.calcOpticalFlowPyrLK(
      prevGray, currGray, ptsMat, nextPts, status, err,
      new cv.Size(15, 15), 2,
      new cv.TermCriteria(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 15, 0.03)
    );

    const dxs = [], dys = [], goodCoords = [];
    for (let i = 0; i < status.rows; i++) {
      if (status.data[i] === 1) {
        const ox = ptsMat.data32F[i * 2], oy = ptsMat.data32F[i * 2 + 1];
        const nx = nextPts.data32F[i * 2], ny = nextPts.data32F[i * 2 + 1];
        dxs.push(nx - ox);
        dys.push(ny - oy);
        goodCoords.push(nx, ny);
      }
    }
    nextPts.delete();
    status.delete();
    err.delete();

    if (dxs.length < 4) return { nextPts: null, delta: null };
    dxs.sort((a, b) => a - b);
    dys.sort((a, b) => a - b);
    const mdx = dxs[Math.floor(dxs.length / 2)];
    const mdy = dys[Math.floor(dys.length / 2)];
    const filteredMat = cv.matFromArray(goodCoords.length / 2, 1, cv.CV_32FC2, goodCoords);
    if (Math.abs(mdx) > 8 || Math.abs(mdy) > 8) {
      return { nextPts: filteredMat, delta: { dx: 0, dy: 0 } };
    }
    return { nextPts: filteredMat, delta: { dx: mdx, dy: mdy } };
  }

  shiftRoi(roi, dx, dy, wImg, hImg) {
    if (!roi) return null;
    return {
      x: Math.max(0, Math.min(wImg - roi.w, Math.round(roi.x + dx))),
      y: Math.max(0, Math.min(hImg - roi.h, Math.round(roi.y + dy))),
      w: roi.w,
      h: roi.h,
    };
  }

  process(rgbaMat, ctx) {
    const currGray = this.preprocessGray(rgbaMat);
    if (!this.prevGray || (!this.ptsLeft && !this.ptsRight)) {
      const ok = this.detectShoulderRois(currGray);
      if (this.prevGray) this.prevGray.delete();
      this.prevGray = currGray;
      return { signalValue: null, status: ok ? "ROI bahu terdeteksi" : "Wajah tidak terdeteksi - posisikan diri di tengah" };
    }

    const resL = this.trackRoi(this.prevGray, currGray, this.ptsLeft);
    const resR = this.trackRoi(this.prevGray, currGray, this.ptsRight);
    if (this.ptsLeft) this.ptsLeft.delete();
    if (this.ptsRight) this.ptsRight.delete();

    if (resL.delta) this.roiLeft = this.shiftRoi(this.roiLeft, resL.delta.dx, resL.delta.dy, currGray.cols, currGray.rows);
    if (resR.delta) this.roiRight = this.shiftRoi(this.roiRight, resR.delta.dx, resR.delta.dy, currGray.cols, currGray.rows);

    this.ptsLeft = resL.nextPts || (this.roiLeft ? this.sampleFeatures(currGray, this.roiLeft) : null);
    this.ptsRight = resR.nextPts || (this.roiRight ? this.sampleFeatures(currGray, this.roiRight) : null);

    this.prevGray.delete();
    this.prevGray = currGray;

    const deltas = [resL.delta, resR.delta].filter(Boolean);
    if (deltas.length === 0) {
      this.reset();
      return { signalValue: null, status: "Titik hilang, mendeteksi ulang ROI..." };
    }

    const meanDy = deltas.reduce((acc, d) => acc + -d.dy, 0) / deltas.length;
    this.accumulatedY += meanDy;

    // Draw ROIs and tracked green dots
    ctx.lineWidth = 2;
    ctx.strokeStyle = "#00c8ff";
    for (const roi of [this.roiLeft, this.roiRight]) {
      if (roi) ctx.strokeRect(roi.x, roi.y, roi.w, roi.h);
    }
    ctx.fillStyle = "#00ff00";
    for (const mat of [this.ptsLeft, this.ptsRight]) {
      if (mat) {
        for (let i = 0; i < mat.rows; i++) {
          ctx.beginPath();
          ctx.arc(mat.data32F[i * 2], mat.data32F[i * 2 + 1], 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    return { signalValue: this.accumulatedY, status: "Klasik: Optical Flow LK aktif" };
  }
}

// ============================================================
// 3. App Controller & UI Rendering
// ============================================================

const videoEl = document.getElementById("webcam");
const videoCanvas = document.getElementById("video-canvas");
const videoCtx = videoCanvas.getContext("2d");
const signalCanvas = document.getElementById("signal-canvas");
const signalCtx = signalCanvas.getContext("2d");

const engineStatusEl = document.getElementById("engine-status");
const videoMsgEl = document.getElementById("video-msg");
const fpsBadgeEl = document.getElementById("fps-badge");
const trackingStateEl = document.getElementById("tracking-state");
const bpmPeakEl = document.getElementById("bpm-peak");
const bpmFftEl = document.getElementById("bpm-fft");
const totalBreathsEl = document.getElementById("total-breaths");
const windowSecEl = document.getElementById("window-sec");
const signalMetaEl = document.getElementById("signal-meta");

const btnCamera = document.getElementById("btn-camera");
const btnPose = document.getElementById("btn-pose");
const btnClassic = document.getElementById("btn-classic");
const btnReset = document.getElementById("btn-reset");
const chkRaw = document.getElementById("chk-raw");

let mode = "POSE";
let running = false;
let stream = null;
let poseLandmarker = null;
let cvReady = false;
let cvLoading = false;
let emaY = null;
let lastVideoTime = -1;
let lastProcessTime = 0;
let lastAnalysisTime = 0;
let lastAnalysis = null;
let prevFrameTime = performance.now();
let fps = 0;

const classicalTracker = new ClassicalTracker();
const processor = new SignalProcessor(30.0, 15.0, 12.0, 0.0085);

function updateEngineBadge() {
  const poseOk = poseLandmarker !== null;
  if (poseOk && cvReady) {
    engineStatusEl.textContent = "MediaPipe + OpenCV.js Siap";
  } else if (poseOk && cvLoading) {
    engineStatusEl.textContent = "Memuat OpenCV.js...";
  } else if (poseOk) {
    engineStatusEl.textContent = "MediaPipe Siap";
  } else {
    engineStatusEl.textContent = "Memuat model Pose...";
  }
}

async function initLibraries() {
  try {
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm"
    );
    try {
      poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "./models/pose_landmarker_lite.task",
        },
        runningMode: "VIDEO",
        numPoses: 1,
      });
    } catch (_) {
      poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        },
        runningMode: "VIDEO",
        numPoses: 1,
      });
    }
    updateEngineBadge();
  } catch (err) {
    engineStatusEl.textContent = "Gagal memuat MediaPipe: " + err.message;
  }
}

function loadOpenCvLazily() {
  if (cvReady || cvLoading) return;
  if (typeof cv !== "undefined" && cv.Mat) {
    cvReady = true;
    classicalTracker.initCascade();
    updateEngineBadge();
    return;
  }
  cvLoading = true;
  updateEngineBadge();
  const script = document.createElement("script");
  script.src = "https://docs.opencv.org/4.10.0/opencv.js";
  script.async = true;
  script.onload = () => {
    const waitMat = () => {
      if (typeof cv !== "undefined" && cv.Mat) {
        cvReady = true;
        cvLoading = false;
        classicalTracker.initCascade();
        updateEngineBadge();
      } else {
        setTimeout(waitMat, 150);
      }
    };
    waitMat();
  };
  script.onerror = () => {
    cvLoading = false;
    engineStatusEl.textContent = "Gagal memuat OpenCV.js";
  };
  document.head.appendChild(script);
}

function drawSignalChart(analysis, showRaw, minPlotScale) {
  // Samakan resolusi internal kanvas dengan ukuran tampil agar garis tetap tajam di layar HP
  const dpr = window.devicePixelRatio || 1;
  const cssW = signalCanvas.clientWidth || 640;
  const cssH = signalCanvas.clientHeight || 210;
  const wantW = Math.round(cssW * dpr);
  const wantH = Math.round(cssH * dpr);
  if (signalCanvas.width !== wantW || signalCanvas.height !== wantH) {
    signalCanvas.width = wantW;
    signalCanvas.height = wantH;
  }

  // Gambar dalam satuan CSS piksel; transform menangani kerapatan piksel layar
  signalCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const w = cssW;
  const h = cssH;
  signalCtx.fillStyle = "#10131b";
  signalCtx.fillRect(0, 0, w, h);

  const padL = 16, padR = 16, padT = 16, padB = 16;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const midY = padT + plotH / 2;

  signalCtx.strokeStyle = "#242a38";
  signalCtx.lineWidth = 1;
  signalCtx.strokeRect(padL, padT, plotW, plotH);
  signalCtx.beginPath();
  signalCtx.moveTo(padL, midY);
  signalCtx.lineTo(padL + plotW, midY);
  signalCtx.stroke();

  if (!analysis || analysis.filtered.length < 2) {
    // Keadaan kosong: beri keterangan agar panel gelap tidak tampak seperti galat
    signalCtx.fillStyle = "#5c6577";
    signalCtx.font = '13px "JetBrains Mono", ui-monospace, monospace';
    signalCtx.textAlign = "center";
    signalCtx.textBaseline = "middle";
    signalCtx.fillText("Menunggu data sinyal dari kamera", w / 2, midY - 8);
    signalCtx.font = '11px "Inter", system-ui, sans-serif';
    signalCtx.fillText("Tekan Mulai Kamera pada bagian Kontrol Sesi", w / 2, midY + 12);
    return;
  }

  let maxAbs = minPlotScale;
  for (let i = 0; i < analysis.filtered.length; i++) {
    maxAbs = Math.max(maxAbs, Math.abs(analysis.filtered[i]));
    if (showRaw) maxAbs = Math.max(maxAbs, Math.abs(analysis.rawDetrended[i]));
  }

  const drawLine = (arr, color, lineWidth) => {
    signalCtx.strokeStyle = color;
    signalCtx.lineWidth = lineWidth;
    signalCtx.beginPath();
    for (let i = 0; i < arr.length; i++) {
      const x = padL + (i / (arr.length - 1)) * plotW;
      const y = midY - (arr[i] / maxAbs) * (plotH * 0.42);
      if (i === 0) signalCtx.moveTo(x, y);
      else signalCtx.lineTo(x, y);
    }
    signalCtx.stroke();
  };

  if (showRaw) drawLine(analysis.rawDetrended, "#6b7280", 1.2);
  drawLine(analysis.filtered, "#00e68c", 2.2);

  signalCtx.fillStyle = "#ff8c00";
  for (const idx of analysis.peakIndices) {
    const x = padL + (idx / (analysis.filtered.length - 1)) * plotW;
    const y = midY - (analysis.filtered[idx] / maxAbs) * (plotH * 0.42);
    signalCtx.beginPath();
    signalCtx.arc(x, y, 4.5, 0, Math.PI * 2);
    signalCtx.fill();
  }
}

function loop() {
  if (!running) return;
  const now = performance.now();
  // Batasi ke ~18 FPS (55ms) agar main thread tidak freeze / Page Not Responding
  if (now - lastProcessTime < 55) {
    requestAnimationFrame(loop);
    return;
  }
  lastProcessTime = now;

  const dt = (now - prevFrameTime) / 1000;
  prevFrameTime = now;
  if (dt > 0) {
    const inst = 1 / dt;
    fps = fps === 0 ? inst : 0.9 * fps + 0.1 * inst;
    fpsBadgeEl.textContent = `FPS: ${fps.toFixed(1)}`;
  }

  if (videoEl.readyState >= 2) {
    const w = videoCanvas.width;
    const h = videoCanvas.height;
    videoCtx.save();
    videoCtx.translate(w, 0);
    videoCtx.scale(-1, 1);
    videoCtx.drawImage(videoEl, 0, 0, w, h);
    videoCtx.restore();

    let signalVal = null;
    let statusText = "";

    if (mode === "POSE") {
      if (!poseLandmarker) {
        statusText = "Menunggu model Pose...";
      } else if (videoEl.currentTime !== lastVideoTime) {
        lastVideoTime = videoEl.currentTime;
        const result = poseLandmarker.detectForVideo(videoCanvas, now);
        if (result.landmarks && result.landmarks.length > 0) {
          const lm = result.landmarks[0];
          const l = lm[11], r = lm[12];
          if ((l.visibility ?? 1) >= 0.4 && (r.visibility ?? 1) >= 0.4) {
            const sw = Math.abs(l.x - r.x);
            if (sw >= 0.05) {
              const rawY = -((l.y + r.y) / 2) / sw;
              if (emaY === null) {
                emaY = rawY;
              } else {
                // Batasi lonjakan anomali antar-frame maks 0.035 lebar bahu agar filter tidak berosilasi
                const delta = Math.max(-0.035, Math.min(0.035, rawY - emaY));
                emaY = emaY + 0.25 * delta;
              }
              signalVal = emaY;
              statusText = "Pose: MediaPipe (11 & 12) aktif";

              const lx = l.x * w, ly = l.y * h;
              const rx = r.x * w, ry = r.y * h;
              videoCtx.strokeStyle = "#ffb400";
              videoCtx.lineWidth = 2.5;
              videoCtx.beginPath();
              videoCtx.moveTo(lx, ly);
              videoCtx.lineTo(rx, ry);
              videoCtx.stroke();

              for (const [px, py, lbl] of [[lx, ly, "11"], [rx, ry, "12"]]) {
                videoCtx.fillStyle = "#00ff78";
                videoCtx.beginPath();
                videoCtx.arc(px, py, 6, 0, Math.PI * 2);
                videoCtx.fill();
                videoCtx.fillStyle = "#ffffff";
                videoCtx.font = "12px sans-serif";
                videoCtx.fillText(lbl, px + 8, py - 6);
              }
            } else {
              statusText = "Lebar bahu terlalu kecil";
            }
          } else {
            statusText = "Bahu kurang jelas - mundur sedikit";
          }
        } else {
          statusText = "Pose tidak terdeteksi - pastikan bahu terlihat";
        }
      }
    } else {
      if (!cvReady) {
        statusText = "Menunggu OpenCV.js...";
      } else {
        const rgbaMat = cv.imread(videoCanvas);
        const res = classicalTracker.process(rgbaMat, videoCtx);
        rgbaMat.delete();
        signalVal = res.signalValue;
        statusText = res.status;
      }
    }

    if (signalVal !== null) processor.addSample(now / 1000, signalVal);

    if (now - lastAnalysisTime >= 250) {
      lastAnalysis = processor.analyze();
      lastAnalysisTime = now;

      if (lastAnalysis) {
        windowSecEl.textContent = `${lastAnalysis.duration.toFixed(1)}s`;
        totalBreathsEl.textContent = `${lastAnalysis.totalBreaths}`;
        signalMetaEl.textContent = `std(6s): ${lastAnalysis.recentStd.toFixed(4)} (ambang ${lastAnalysis.minStd.toFixed(4)})`;

        if (!lastAnalysis.ready) {
          bpmPeakEl.textContent = "...";
          bpmFftEl.textContent = "...";
        } else if (!lastAnalysis.hasBreathing) {
          bpmPeakEl.textContent = "--";
          bpmFftEl.textContent = "--";
        } else {
          bpmPeakEl.textContent = lastAnalysis.bpmPeaks ? lastAnalysis.bpmPeaks.toFixed(1) : "--";
          bpmFftEl.textContent = lastAnalysis.bpmFft ? lastAnalysis.bpmFft.toFixed(1) : "--";
        }
      }
      drawSignalChart(lastAnalysis, chkRaw.checked, mode === "POSE" ? 0.02 : 1.5);
    }

    // Tampilkan status tanpa kedap-kedip: jika tracking aktif, tampilkan status napas
    if (signalVal === null && statusText) {
      trackingStateEl.textContent = statusText;
    } else if (lastAnalysis) {
      if (!lastAnalysis.ready) {
        trackingStateEl.textContent = `Mengumpulkan data (${lastAnalysis.duration.toFixed(0)}s / 12s)`;
      } else if (!lastAnalysis.hasBreathing) {
        trackingStateEl.textContent = "Diam / napas tidak terdeteksi";
      } else {
        trackingStateEl.textContent = mode === "POSE" ? "Pose Aktif (11 & 12)" : "Klasik Aktif (Optical Flow)";
      }
    } else if (statusText) {
      trackingStateEl.textContent = statusText;
    }
  }

  requestAnimationFrame(loop);
}

async function toggleCamera() {
  if (running) {
    running = false;
    if (stream) stream.getTracks().forEach((t) => t.stop());
    stream = null;
    videoMsgEl.style.display = "flex";
    videoMsgEl.textContent = "Kamera dimatikan";
    btnCamera.textContent = "Mulai Kamera";
    btnCamera.classList.remove("stop");
    return;
  }

  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
      audio: false,
    });
    videoEl.srcObject = stream;
    await videoEl.play();
    videoMsgEl.style.display = "none";
    running = true;
    btnCamera.textContent = "Matikan Kamera";
    btnCamera.classList.add("stop");
    prevFrameTime = performance.now();
    requestAnimationFrame(loop);
  } catch (err) {
    alert("Gagal mengakses kamera: " + err.message);
  }
}

function setMethod(nextMode) {
  mode = nextMode;
  if (mode === "KLASIK") loadOpenCvLazily();
  btnPose.classList.toggle("active", mode === "POSE");
  btnClassic.classList.toggle("active", mode === "KLASIK");
  emaY = null;
  classicalTracker.reset();
  processor.reset();
  processor.setNoiseFloor(mode === "POSE" ? 0.0085 : 0.35);
  lastAnalysis = null;
  bpmPeakEl.textContent = "--";
  bpmFftEl.textContent = "--";
  totalBreathsEl.textContent = "0";
  windowSecEl.textContent = "0.0s";
  drawSignalChart(null, chkRaw.checked, mode === "POSE" ? 0.02 : 1.5);
}

btnCamera.addEventListener("click", toggleCamera);
btnPose.addEventListener("click", () => setMethod("POSE"));
btnClassic.addEventListener("click", () => setMethod("KLASIK"));
btnReset.addEventListener("click", () => setMethod(mode));
chkRaw.addEventListener("change", () => drawSignalChart(lastAnalysis, chkRaw.checked, mode === "POSE" ? 0.02 : 1.5));

// Gambar ulang saat lebar berubah (rotasi HP / ubah ukuran jendela) agar kanvas tetap tajam
let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    drawSignalChart(lastAnalysis, chkRaw.checked, mode === "POSE" ? 0.02 : 1.5);
  }, 120);
});

initLibraries();
drawSignalChart(null, true, 0.02);
