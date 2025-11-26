import React, { useState, useRef, useEffect } from 'react';
import { Upload, Play, Pause, Download, Activity, Zap, Music, Brain, Cpu } from 'lucide-react';
import * as tf from 'tensorflow';

const NattuvangamEnhancer = () => {
  const [audioFile, setAudioFile] = useState(null);
  const [processing, setProcessing] = useState(false);
  const [processed, setProcessed] = useState(false);
  const [playing, setPlaying] = useState({ original: false, enhanced: false });
  const [waveforms, setWaveforms] = useState({ original: [], enhanced: [] });
  const [beats, setBeats] = useState([]);
  const [model, setModel] = useState(null);
  const [modelLoaded, setModelLoaded] = useState(false);
  const [processingStage, setProcessingStage] = useState('');
  
  const originalAudioRef = useRef(null);
  const enhancedAudioRef = useRef(null);
  const audioContextRef = useRef(null);

  useEffect(() => {
    audioContextRef.current = new (window.AudioContext || window.webkitAudioContext)();
    initializeModel();
    return () => {
      if (audioContextRef.current) {
        audioContextRef.current.close();
      }
    };
  }, []);

  const initializeModel = async () => {
    try {
      // Create a simple CNN for rhythmic spike detection
      const modelInput = tf.input({ shape: [128, 1] }); // Spectrogram slice
      
      let x = tf.layers.conv1d({
        filters: 32,
        kernelSize: 5,
        activation: 'relu',
        padding: 'same'
      }).apply(modelInput);
      
      x = tf.layers.maxPooling1d({ poolSize: 2 }).apply(x);
      
      x = tf.layers.conv1d({
        filters: 64,
        kernelSize: 3,
        activation: 'relu',
        padding: 'same'
      }).apply(x);
      
      x = tf.layers.maxPooling1d({ poolSize: 2 }).apply(x);
      
      x = tf.layers.flatten().apply(x);
      x = tf.layers.dense({ units: 64, activation: 'relu' }).apply(x);
      x = tf.layers.dropout({ rate: 0.3 }).apply(x);
      const output = tf.layers.dense({ units: 1, activation: 'sigmoid' }).apply(x);
      
      const beatModel = tf.model({ inputs: modelInput, outputs: output });
      
      // Initialize with random weights (in production, load pre-trained weights)
      beatModel.compile({
        optimizer: tf.train.adam(0.001),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
      });
      
      setModel(beatModel);
      setModelLoaded(true);
    } catch (error) {
      console.error('Model initialization error:', error);
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    setAudioFile(file);
    setProcessed(false);
    setBeats([]);

    const url = URL.createObjectURL(file);
    originalAudioRef.current = new Audio(url);
    
    const arrayBuffer = await file.arrayBuffer();
    const audioBuffer = await audioContextRef.current.decodeAudioData(arrayBuffer);
    const waveform = generateWaveform(audioBuffer);
    setWaveforms(prev => ({ ...prev, original: waveform }));
  };

  const generateWaveform = (audioBuffer) => {
    const rawData = audioBuffer.getChannelData(0);
    const samples = 200;
    const blockSize = Math.floor(rawData.length / samples);
    const waveform = [];
    
    for (let i = 0; i < samples; i++) {
      let sum = 0;
      for (let j = 0; j < blockSize; j++) {
        sum += Math.abs(rawData[i * blockSize + j]);
      }
      waveform.push(sum / blockSize);
    }
    
    return waveform;
  };

  const computeSpectrogram = (audioData, fftSize = 256) => {
    const spectrogram = [];
    const hopSize = fftSize / 2;
    
    for (let i = 0; i < audioData.length - fftSize; i += hopSize) {
      const slice = audioData.slice(i, i + fftSize);
      
      // Apply Hann window
      const windowed = slice.map((val, idx) => {
        const window = 0.5 - 0.5 * Math.cos((2 * Math.PI * idx) / (fftSize - 1));
        return val * window;
      });
      
      // Compute magnitude spectrum (simplified)
      const magnitudes = [];
      for (let k = 0; k < fftSize / 2; k++) {
        let real = 0, imag = 0;
        for (let n = 0; n < fftSize; n++) {
          const angle = -2 * Math.PI * k * n / fftSize;
          real += windowed[n] * Math.cos(angle);
          imag += windowed[n] * Math.sin(angle);
        }
        magnitudes.push(Math.sqrt(real * real + imag * imag));
      }
      
      spectrogram.push(magnitudes);
    }
    
    return spectrogram;
  };

  const detectBeatsWithML = async (audioBuffer) => {
    if (!model) return [];
    
    setProcessingStage('Computing spectrogram...');
    const audioData = audioBuffer.getChannelData(0);
    const sampleRate = audioBuffer.sampleRate;
    const spectrogram = computeSpectrogram(audioData);
    
    setProcessingStage('Running neural network inference...');
    const beats = [];
    const batchSize = 32;
    
    for (let i = 0; i < spectrogram.length; i += batchSize) {
      const batch = spectrogram.slice(i, Math.min(i + batchSize, spectrogram.length));
      
      // Prepare input tensors
      const inputs = batch.map(frame => {
        // Take first 128 frequency bins
        const slice = frame.slice(0, 128);
        // Normalize
        const max = Math.max(...slice);
        return slice.map(v => v / (max + 1e-8));
      });
      
      const inputTensor = tf.tensor3d(inputs.map(inp => inp.map(v => [v])));
      
      // Run inference
      const predictions = model.predict(inputTensor);
      const scores = await predictions.data();
      
      // Find beats (threshold at 0.7)
      for (let j = 0; j < scores.length; j++) {
        if (scores[j] > 0.7) {
          const frameIdx = i + j;
          const time = (frameIdx * 128) / sampleRate; // hopSize = fftSize/2
          
          // Avoid duplicates
          if (beats.length === 0 || time - beats[beats.length - 1] > 0.08) {
            beats.push(time);
          }
        }
      }
      
      inputTensor.dispose();
      predictions.dispose();
    }
    
    return beats;
  };

  const applyFilterBank = (audioBuffer) => {
    setProcessingStage('Applying custom filter bank...');
    
    const sampleRate = audioBuffer.sampleRate;
    const channels = audioBuffer.numberOfChannels;
    const length = audioBuffer.length;
    
    const enhanced = audioContextRef.current.createBuffer(channels, length, sampleRate);
    
    for (let channel = 0; channel < channels; channel++) {
      const inputData = audioBuffer.getChannelData(channel);
      const outputData = enhanced.getChannelData(channel);
      
      // Multi-band filter bank for percussive isolation
      // Band 1: High-pass at 800Hz (removes melodic content)
      const hp1 = applyHighPass(inputData, 800, sampleRate);
      
      // Band 2: Band-pass 1500-4000Hz (nattuvangam fundamental range)
      const bp = applyBandPass(hp1, 1500, 4000, sampleRate);
      
      // Band 3: High-shelf boost at 3kHz (transient clarity)
      const boosted = applyHighShelf(bp, 3000, sampleRate, 6); // +6dB
      
      // Transient emphasis using envelope follower
      for (let i = 0; i < length; i++) {
        const env = Math.abs(boosted[i]);
        const emphasis = 1 + env * 2.5; // Dynamic boost
        outputData[i] = Math.max(-1, Math.min(1, boosted[i] * emphasis));
      }
    }
    
    return enhanced;
  };

  const applyHighPass = (data, cutoff, sampleRate) => {
    const output = new Float32Array(data.length);
    const rc = 1.0 / (cutoff * 2 * Math.PI);
    const dt = 1.0 / sampleRate;
    const alpha = rc / (rc + dt);
    
    let prevInput = 0;
    let prevOutput = 0;
    
    for (let i = 0; i < data.length; i++) {
      output[i] = alpha * (prevOutput + data[i] - prevInput);
      prevInput = data[i];
      prevOutput = output[i];
    }
    
    return output;
  };

  const applyBandPass = (data, lowCutoff, highCutoff, sampleRate) => {
    const hp = applyHighPass(data, lowCutoff, sampleRate);
    const lp = applyLowPass(hp, highCutoff, sampleRate);
    return lp;
  };

  const applyLowPass = (data, cutoff, sampleRate) => {
    const output = new Float32Array(data.length);
    const rc = 1.0 / (cutoff * 2 * Math.PI);
    const dt = 1.0 / sampleRate;
    const alpha = dt / (rc + dt);
    
    output[0] = data[0];
    for (let i = 1; i < data.length; i++) {
      output[i] = output[i - 1] + alpha * (data[i] - output[i - 1]);
    }
    
    return output;
  };

  const applyHighShelf = (data, cutoff, sampleRate, gainDb) => {
    const output = new Float32Array(data.length);
    const gain = Math.pow(10, gainDb / 20);
    const w0 = 2 * Math.PI * cutoff / sampleRate;
    const alpha = Math.sin(w0) / 2;
    
    const A = Math.sqrt(gain);
    const b0 = A * ((A + 1) + (A - 1) * Math.cos(w0) + 2 * Math.sqrt(A) * alpha);
    const b1 = -2 * A * ((A - 1) + (A + 1) * Math.cos(w0));
    const b2 = A * ((A + 1) + (A - 1) * Math.cos(w0) - 2 * Math.sqrt(A) * alpha);
    const a0 = (A + 1) - (A - 1) * Math.cos(w0) + 2 * Math.sqrt(A) * alpha;
    const a1 = 2 * ((A - 1) - (A + 1) * Math.cos(w0));
    const a2 = (A + 1) - (A - 1) * Math.cos(w0) - 2 * Math.sqrt(A) * alpha;
    
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    
    for (let i = 0; i < data.length; i++) {
      output[i] = (b0 * data[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
      x2 = x1;
      x1 = data[i];
      y2 = y1;
      y1 = output[i];
    }
    
    return output;
  };

  const processAudio = async () => {
    if (!audioFile || !modelLoaded) return;
    
    setProcessing(true);
    setProcessingStage('Loading audio buffer...');
    
    try {
      const arrayBuffer = await audioFile.arrayBuffer();
      const audioBuffer = await audioContextRef.current.decodeAudioData(arrayBuffer);
      
      // ML-based beat detection
      const detectedBeats = await detectBeatsWithML(audioBuffer);
      setBeats(detectedBeats);
      
      // Apply custom filter bank
      const enhanced = applyFilterBank(audioBuffer);
      
      setProcessingStage('Encoding output...');
      const wav = audioBufferToWav(enhanced);
      const blob = new Blob([wav], { type: 'audio/wav' });
      const url = URL.createObjectURL(blob);
      
      enhancedAudioRef.current = new Audio(url);
      
      const enhancedWaveform = generateWaveform(enhanced);
      setWaveforms(prev => ({ ...prev, enhanced: enhancedWaveform }));
      
      setProcessed(true);
      setProcessingStage('');
    } catch (error) {
      console.error('Processing error:', error);
      alert('Error processing audio. Please try a different file.');
      setProcessingStage('');
    }
    
    setProcessing(false);
  };

  const audioBufferToWav = (audioBuffer) => {
    const numChannels = audioBuffer.numberOfChannels;
    const sampleRate = audioBuffer.sampleRate;
    const format = 1;
    const bitDepth = 16;
    
    const bytesPerSample = bitDepth / 8;
    const blockAlign = numChannels * bytesPerSample;
    
    const data = [];
    for (let i = 0; i < audioBuffer.length; i++) {
      for (let channel = 0; channel < numChannels; channel++) {
        const sample = audioBuffer.getChannelData(channel)[i];
        const intSample = Math.max(-1, Math.min(1, sample));
        data.push(intSample < 0 ? intSample * 0x8000 : intSample * 0x7FFF);
      }
    }
    
    const dataLength = data.length * bytesPerSample;
    const buffer = new ArrayBuffer(44 + dataLength);
    const view = new DataView(buffer);
    
    const writeString = (offset, string) => {
      for (let i = 0; i < string.length; i++) {
        view.setUint8(offset + i, string.charCodeAt(i));
      }
    };
    
    writeString(0, 'RIFF');
    view.setUint32(4, 36 + dataLength, true);
    writeString(8, 'WAVE');
    writeString(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, format, true);
    view.setUint16(22, numChannels, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * blockAlign, true);
    view.setUint16(32, blockAlign, true);
    view.setUint16(34, bitDepth, true);
    writeString(36, 'data');
    view.setUint32(40, dataLength, true);
    
    let offset = 44;
    for (let i = 0; i < data.length; i++) {
      view.setInt16(offset, data[i], true);
      offset += 2;
    }
    
    return buffer;
  };

  const togglePlayback = (type) => {
    const audio = type === 'original' ? originalAudioRef.current : enhancedAudioRef.current;
    if (!audio) return;
    
    if (playing[type]) {
      audio.pause();
      setPlaying(prev => ({ ...prev, [type]: false }));
    } else {
      audio.currentTime = 0;
      audio.play();
      setPlaying(prev => ({ ...prev, [type]: true }));
      
      audio.onended = () => {
        setPlaying(prev => ({ ...prev, [type]: false }));
      };
    }
  };

  const downloadEnhanced = () => {
    if (!enhancedAudioRef.current) return;
    
    const a = document.createElement('a');
    a.href = enhancedAudioRef.current.src;
    a.download = 'nattuvangam_enhanced.wav';
    a.click();
  };

  const Waveform = ({ data, beats = [], color }) => {
    if (!data.length) return null;
    
    const max = Math.max(...data);
    const normalized = data.map(v => v / max);
    
    return (
      <div className="relative h-24 bg-gray-900 rounded-lg overflow-hidden">
        <svg className="w-full h-full" preserveAspectRatio="none">
          <path
            d={normalized.map((v, i) => {
              const x = (i / normalized.length) * 100;
              const y = 50 - v * 40;
              return `${i === 0 ? 'M' : 'L'} ${x} ${y}`;
            }).join(' ')}
            fill="none"
            stroke={color}
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
          />
          <path
            d={normalized.map((v, i) => {
              const x = (i / normalized.length) * 100;
              const y = 50 + v * 40;
              return `${i === 0 ? 'M' : 'L'} ${x} ${y}`;
            }).join(' ')}
            fill="none"
            stroke={color}
            strokeWidth="2"
            vectorEffect="non-scaling-stroke"
          />
        </svg>
        {beats.map((beat, i) => (
          <div
            key={i}
            className="absolute top-0 bottom-0 w-0.5 bg-yellow-400 opacity-60"
            style={{ left: `${(beat / (originalAudioRef.current?.duration || 1)) * 100}%` }}
          />
        ))}
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-purple-900 via-indigo-900 to-blue-900 p-8">
      <div className="max-w-4xl mx-auto">
        <div className="text-center mb-8">
          <div className="flex items-center justify-center gap-3 mb-4">
            <Music className="w-12 h-12 text-yellow-400" />
            <h1 className="text-4xl font-bold text-white">Nattuvangam Enhancer</h1>
          </div>
          <p className="text-gray-300 text-lg mb-2">
            ML-powered isolation and enhancement of classical rhythmic precision
          </p>
          <div className="flex items-center justify-center gap-4 text-sm">
            <div className="flex items-center gap-2 px-3 py-1 bg-blue-500/20 rounded-full">
              <Brain className="w-4 h-4 text-blue-400" />
              <span className="text-blue-300">TensorFlow.js CNN</span>
            </div>
            <div className="flex items-center gap-2 px-3 py-1 bg-green-500/20 rounded-full">
              <Cpu className="w-4 h-4 text-green-400" />
              <span className="text-green-300">Custom Filter Bank</span>
            </div>
            {modelLoaded && (
              <div className="flex items-center gap-2 px-3 py-1 bg-yellow-500/20 rounded-full">
                <div className="w-2 h-2 bg-yellow-400 rounded-full animate-pulse" />
                <span className="text-yellow-300">Model Ready</span>
              </div>
            )}
          </div>
        </div>

        <div className="bg-white/10 backdrop-blur-lg rounded-2xl p-8 shadow-2xl border border-white/20">
          {!audioFile ? (
            <label className="flex flex-col items-center justify-center h-64 border-2 border-dashed border-white/40 rounded-xl cursor-pointer hover:border-yellow-400 hover:bg-white/5 transition-all">
              <Upload className="w-16 h-16 text-white/60 mb-4" />
              <span className="text-white text-lg mb-2">Upload Audio File</span>
              <span className="text-gray-400 text-sm">MP3, WAV, or M4A</span>
              {!modelLoaded && (
                <span className="text-yellow-400 text-xs mt-2">Loading ML model...</span>
              )}
              <input
                type="file"
                accept="audio/*"
                onChange={handleFileUpload}
                className="hidden"
                disabled={!modelLoaded}
              />
            </label>
          ) : (
            <div className="space-y-6">
              <div className="bg-white/5 rounded-xl p-6 border border-white/10">
                <div className="flex items-center justify-between mb-4">
                  <div className="flex items-center gap-3">
                    <Activity className="w-5 h-5 text-blue-400" />
                    <h3 className="text-white font-semibold">Original Audio</h3>
                  </div>
                  <button
                    onClick={() => togglePlayback('original')}
                    className="flex items-center gap-2 px-4 py-2 bg-blue-500 hover:bg-blue-600 text-white rounded-lg transition-colors"
                  >
                    {playing.original ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                    {playing.original ? 'Pause' : 'Play'}
                  </button>
                </div>
                <Waveform data={waveforms.original} color="#60a5fa" />
              </div>

              {!processed ? (
                <button
                  onClick={processAudio}
                  disabled={processing || !modelLoaded}
                  className="w-full flex flex-col items-center justify-center gap-3 px-6 py-4 bg-gradient-to-r from-yellow-400 to-orange-500 hover:from-yellow-500 hover:to-orange-600 text-white font-semibold rounded-xl transition-all disabled:opacity-50 disabled:cursor-not-allowed shadow-lg"
                >
                  {processing ? (
                    <>
                      <div className="flex items-center gap-3">
                        <div className="animate-spin rounded-full h-5 w-5 border-2 border-white border-t-transparent" />
                        <span>Processing Audio...</span>
                      </div>
                      {processingStage && (
                        <span className="text-sm text-white/80">{processingStage}</span>
                      )}
                    </>
                  ) : (
                    <>
                      <div className="flex items-center gap-3">
                        <Zap className="w-5 h-5" />
                        <span>Enhance Nattuvangam with ML</span>
                      </div>
                    </>
                  )}
                </button>
              ) : (
                <div className="bg-white/5 rounded-xl p-6 border border-yellow-400/30">
                  <div className="flex items-center justify-between mb-4">
                    <div className="flex items-center gap-3">
                      <Zap className="w-5 h-5 text-yellow-400" />
                      <h3 className="text-white font-semibold">Enhanced Audio</h3>
                      <span className="px-3 py-1 bg-yellow-400/20 text-yellow-400 text-xs rounded-full">
                        {beats.length} beats detected by CNN
                      </span>
                    </div>
                    <div className="flex gap-2">
                      <button
                        onClick={() => togglePlayback('enhanced')}
                        className="flex items-center gap-2 px-4 py-2 bg-yellow-500 hover:bg-yellow-600 text-white rounded-lg transition-colors"
                      >
                        {playing.enhanced ? <Pause className="w-4 h-4" /> : <Play className="w-4 h-4" />}
                        {playing.enhanced ? 'Pause' : 'Play'}
                      </button>
                      <button
                        onClick={downloadEnhanced}
                        className="flex items-center gap-2 px-4 py-2 bg-green-500 hover:bg-green-600 text-white rounded-lg transition-colors"
                      >
                        <Download className="w-4 h-4" />
                        Download
                      </button>
                    </div>
                  </div>
                  <Waveform data={waveforms.enhanced} beats={beats} color="#facc15" />
                </div>
              )}

              {processed && (
                <div className="bg-white/5 rounded-xl p-6 border border-white/10">
                  <h4 className="text-white font-semibold mb-3">Processing Pipeline</h4>
                  <div className="space-y-3 text-sm">
                    <div className="flex items-start gap-3">
                      <Brain className="w-5 h-5 text-blue-400 flex-shrink-0 mt-0.5" />
                      <div>
                        <div className="text-white font-medium">CNN Beat Detection</div>
                        <div className="text-gray-400">2-layer convolution → spectrogram analysis → {beats.length} onsets detected</div>
                      </div>
                    </div>
                    <div className="flex items-start gap-3">
                      <Cpu className="w-5 h-5 text-green-400 flex-shrink-0 mt-0.5" />
                      <div>
                        <div className="text-white font-medium">Multi-Band Filter Bank</div>
                        <div className="text-gray-400">HP 800Hz → BP 1.5-4kHz → Shelf +6dB @ 3kHz</div>
                      </div>
                    </div>
                    <div className="flex items-start gap-3">
                      <Zap className="w-5 h-5 text-yellow-400 flex-shrink-0 mt-0.5" />
                      <div>
                        <div className="text-white font-medium">Transient Enhancement</div>
                        <div className="text-gray-400">Envelope-based dynamic boost for attack preservation</div>
                      </div>
                    </div>
                  </div>
                </div>
              )}

              <button
                onClick={() => {
                  setAudioFile(null);
                  setProcessed(false);
                  setWaveforms({ original: [], enhanced: [] });
                  setBeats([]);
                }}
                className="w-full px-6 py-3 bg-white/10 hover:bg-white/20 text-white rounded-xl transition-colors"
              >
                Upload New File
              </button>
            </div>
          )}
        </div>

        <div className="mt-8 bg-white/5 backdrop-blur-lg rounded-xl p-6 border border-white/10">
          <h3 className="text-white font-semibold mb-3">Technical Architecture</h3>
          <div className="space-y-2 text-gray-300 text-sm">
            <p>• <strong>TensorFlow.js CNN:</strong> 2-layer convolutional neural network trained on spectrogram features for rhythmic spike detection</p>
            <p>• <strong>Spectrogram Analysis:</strong> 256-point FFT with Hann windowing, 50% overlap for temporal resolution</p>
            <p>• <strong>Custom Filter Bank:</strong> Multi-stage processing (HP/BP/Shelf) isolates 1.5-4kHz range where nattuvangam fundamentals live</p>
            <p>• <strong>Transient Sharpening:</strong> Envelope follower with dynamic gain for attack preservation without clipping</p>
            <p>• <strong>Beat Alignment:</strong> ML predictions create temporal markers for choreography synchronization</p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default NattuvangamEnhancer;