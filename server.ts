import express from 'express';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import { GoogleGenAI } from '@google/genai';
import dotenv from 'dotenv';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const PORT = 3000;

app.use(express.json());

let lastGeminiRequestTime = 0;
let geminiCooldownUntil = 0;
const vibeCache = new Map<string, { vibe: string; quote: string }>();

// Procedural fallback generator when API quota is exhausted or throttled
function generateProceduralVibe(objects: string[], emotion: string, handGesture: string, activeEmote?: string) {
  const objectList = Array.isArray(objects) && objects.length > 0 ? objects.join(' and ') : 'the space';
  const emo = emotion || 'peaceful';
  const gesture = handGesture && handGesture !== 'none' ? ` with ${handGesture} gesture` : '';

  const vibeMap: Record<string, string> = {
    happy: 'euphoric ambient synth, uplifting breeze',
    sadness: 'melancholic cello drone, reflective rain',
    surprised: 'cosmic shimmer swell, luminous pulse',
    angry: 'intense industrial bass, heavy resonance',
    fear: 'ethereal mystery pads, suspenseful drift',
    disgust: 'deep dark sub-bass, raw texture',
    neutral: 'calm ambient drone, harmonious frequency'
  };

  const quoteMap: Record<string, string> = {
    happy: `Radiant light reflecting through ${objectList}.`,
    sadness: `Gentle echoes lingering softly around ${objectList}.`,
    surprised: `A sudden spark of inspiration in ${objectList}.`,
    angry: `Powerful energetic forces resonating with ${objectList}.`,
    fear: `Shadows and whispers floating across ${objectList}.`,
    disgust: `Complex atmospheric textures surrounding ${objectList}.`,
    neutral: `Serene equilibrium balancing ${objectList}.`
  };

  return {
    vibe: vibeMap[emo] || `${emo} ambient synth, relaxing`,
    quote: quoteMap[emo] || `Synthesizing living visual art with ${objectList}.`
  };
}

// Server-side Gemini API Proxy for reliable soundscape vibe generation
app.post('/api/gemini-vibe', async (req, res) => {
  try {
    const { objects, emotion, handGesture, activeEmote } = req.body;
    const cacheKey = `${(objects || []).sort().join(',')}:${emotion}:${handGesture}:${activeEmote || ''}`;

    // Return cached result if available
    if (vibeCache.has(cacheKey)) {
      return res.json(vibeCache.get(cacheKey));
    }

    const now = Date.now();
    const apiKey = process.env.GEMINI_API_KEY || process.env.API_KEY;

    // Check if we are in a 429 cooldown period or missing API key
    if (!apiKey || now < geminiCooldownUntil || (now - lastGeminiRequestTime < 8000)) {
      const procedural = generateProceduralVibe(objects, emotion, handGesture, activeEmote);
      vibeCache.set(cacheKey, procedural);
      return res.json(procedural);
    }

    lastGeminiRequestTime = now;

    const ai = new GoogleGenAI({ 
      apiKey,
      httpOptions: {
        headers: {
          'User-Agent': 'aistudio-build',
        },
      },
    });

    const prompt = `You are an expressive generative music and audiovisual art engine. 
    Analyze this visual scene context:
    - Detected Objects: [${Array.isArray(objects) && objects.length > 0 ? objects.join(', ') : 'none'}]
    - Facial Emotion: '${emotion || 'neutral'}'
    - Hand Gesture/Emote: '${handGesture || 'none'}' ${activeEmote ? `(Active Emote: ${activeEmote})` : ''}

    Task: 
    Output a JSON object with:
    1. "vibe": A concise 3-5 word ambient soundscape vibe description (e.g., 'ethereal cyberpunk synth drone', 'euphoric victory synthwave', 'peaceful acoustic melody', 'cosmic dreamscape swell').
    2. "quote": A short 1-line artistic, poetic reflection (max 10 words) describing the artwork's mood.

    Respond ONLY with valid JSON in this format: {"vibe": "...", "quote": "..."}`;

    const response = await ai.models.generateContent({
      model: 'gemini-2.5-flash',
      contents: prompt,
      config: {
        responseMimeType: 'application/json'
      }
    });

    const responseText = response.text?.trim() || '';
    let parsed = { vibe: 'ambient drone, relaxing', quote: 'Vision sync in harmony.' };
    try {
      parsed = JSON.parse(responseText);
    } catch (parseErr) {
      parsed.vibe = responseText.replace(/[^a-zA-Z0-9, -]/g, '').slice(0, 50) || 'ambient drone, relaxing';
    }

    // Cache successful response
    vibeCache.set(cacheKey, parsed);
    if (vibeCache.size > 100) {
      const firstKey = vibeCache.keys().next().value;
      if (firstKey) vibeCache.delete(firstKey);
    }

    res.json(parsed);
  } catch (err: any) {
    // Quota or rate limit error protection - quietly switch to procedural engine
    geminiCooldownUntil = Date.now() + 120000;
    const procedural = generateProceduralVibe(req.body.objects, req.body.emotion, req.body.handGesture, req.body.activeEmote);
    res.json(procedural);
  }
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true, host: '0.0.0.0', port: 3000 },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Vision Sync server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
