import { NextRequest, NextResponse } from 'next/server';
import { GoogleGenAI, ThinkingLevel, Type } from '@google/genai';
import { FOOD_101_CLASSES } from '@/lib/food101-classes';
import {
  buildFourModelComparison,
  type VisionSceneAnalysis,
} from '@/lib/classifier-engine';

const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
const ALLOWED_MIME_TYPES = new Set([
  'image/jpeg',
  'image/jpg',
  'image/png',
  'image/webp',
]);

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured on the server.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

const SYSTEM_INSTRUCTION = `You are a strict computer vision evaluator for the ETH Zurich Food-101 benchmark.
Inspect the image carefully and classify it ONLY against the exact 101 canonical Food-101 class IDs:
${FOOD_101_CLASSES.join(', ')}.

Rules:
1. If the photo does NOT show an actual food dish belonging to Food-101 (for example: an empty mug, person, laptop, car, landscape, pet, or beverage without food), you MUST set isFoodInFood101 = false and foodRelevanceScore <= 0.20.
2. If the photo shows a genuine Food-101 dish, set isFoodInFood101 = true and foodRelevanceScore between 0.65 and 0.99 depending on clarity.
3. Set visualDifficulty = "ambiguous" for fine-grained lookalike dishes (e.g. filet_mignon vs steak vs prime_rib, ice_cream vs frozen_yogurt, chocolate_mousse vs chocolate_cake, sashimi vs sushi, apple_pie vs bread_pudding), "moderate" for partially obscured dishes, and "easy" for unmistakable dishes (e.g. ramen, pizza, macarons, sushi, edamame).
4. Always provide 6 rankedCandidates using exact lowercase snake_case class IDs from the 101-class list, ordered from most visually plausible to least.
5. Keep visualSummary to one crisp, concrete sentence (under 24 words) describing what is visible.`;

export async function POST(req: NextRequest) {
  try {
    // Optional pass-through when the user runs the local Python FastAPI server
    const fastApiBase = process.env.FASTAPI_BACKEND_URL?.trim();
    const contentType = req.headers.get('content-type') ?? '';

    let imageBytes: Buffer;
    let mimeType = 'image/jpeg';

    if (contentType.includes('multipart/form-data')) {
      const formData = await req.formData();
      const file = formData.get('file');
      if (!file || !(file instanceof File)) {
        return NextResponse.json(
          { error: 'Please attach an image file under the "file" field.' },
          { status: 400 }
        );
      }
      if (!ALLOWED_MIME_TYPES.has(file.type.toLowerCase())) {
        return NextResponse.json(
          { error: 'Unsupported file type. Upload a JPEG, PNG, or WebP photo.' },
          { status: 400 }
        );
      }
      if (file.size > MAX_IMAGE_BYTES) {
        return NextResponse.json(
          { error: 'Image exceeds the 8 MB upload limit.' },
          { status: 400 }
        );
      }

      if (fastApiBase) {
        const proxyForm = new FormData();
        proxyForm.append('file', file, file.name || 'upload.jpg');
        const upstream = await fetch(`${fastApiBase.replace(/\/$/, '')}/predict`, {
          method: 'POST',
          body: proxyForm,
        });
        const upstreamJson = await upstream.json();
        return NextResponse.json(upstreamJson, { status: upstream.status });
      }

      imageBytes = Buffer.from(await file.arrayBuffer());
      mimeType = file.type === 'image/jpg' ? 'image/jpeg' : file.type;
    } else {
      const body = (await req.json().catch(() => null)) as {
        imageBase64?: string;
        mimeType?: string;
      } | null;
      if (!body?.imageBase64) {
        return NextResponse.json(
          { error: 'Provide either multipart form-data ("file") or JSON { imageBase64, mimeType }.' },
          { status: 400 }
        );
      }
      mimeType = body.mimeType && ALLOWED_MIME_TYPES.has(body.mimeType) ? body.mimeType : 'image/jpeg';
      imageBytes = Buffer.from(body.imageBase64, 'base64');
      if (imageBytes.byteLength > MAX_IMAGE_BYTES) {
        return NextResponse.json(
          { error: 'Image exceeds the 8 MB upload limit.' },
          { status: 400 }
        );
      }
    }

    const ai = getGeminiClient();
    const requestContents = {
      parts: [
        {
          inlineData: {
            mimeType,
            data: imageBytes.toString('base64'),
          },
        },
        {
          text: 'Classify this image against the 101 Food-101 classes and return the structured JSON evaluation.',
        },
      ],
    };

    const responseSchema = {
      type: Type.OBJECT,
      properties: {
        isFoodInFood101: { type: Type.BOOLEAN },
        foodRelevanceScore: { type: Type.NUMBER },
        visualDifficulty: {
          type: Type.STRING,
          enum: ['easy', 'moderate', 'ambiguous'],
        },
        visualSummary: { type: Type.STRING },
        confusableCousin: { type: Type.STRING },
        rankedCandidates: {
          type: Type.ARRAY,
          items: {
            type: Type.OBJECT,
            properties: {
              classId: { type: Type.STRING },
              likelihood: { type: Type.NUMBER },
            },
            required: ['classId', 'likelihood'],
          },
        },
      },
      required: [
        'isFoodInFood101',
        'foodRelevanceScore',
        'visualDifficulty',
        'visualSummary',
        'rankedCandidates',
      ],
    };

    const modelAttempts: Array<{ model: string; thinkingLevel: ThinkingLevel }> = [
      { model: 'gemini-4-hydrogen', thinkingLevel: ThinkingLevel.LOW },
      { model: 'gemini-3.1-flash-lite', thinkingLevel: ThinkingLevel.MINIMAL },
      { model: 'gemini-3.1-flash-lite', thinkingLevel: ThinkingLevel.MINIMAL },
    ];

    let rawText = '';
    let lastError: unknown = null;

    for (let attempt = 0; attempt < modelAttempts.length; attempt += 1) {
      const { model, thinkingLevel } = modelAttempts[attempt];
      try {
        const response = await ai.models.generateContent({
          model,
          contents: requestContents,
          config: {
            systemInstruction: SYSTEM_INSTRUCTION,
            thinkingConfig: { thinkingLevel },
            responseMimeType: 'application/json',
            responseSchema,
          },
        });
        rawText = (response.text ?? '').trim();
        if (rawText) break;
      } catch (err) {
        lastError = err;
        const text = err instanceof Error ? err.message : String(err);
        const isTransient = /503|UNAVAILABLE|429|overloaded|high demand/i.test(text);
        if (!isTransient || attempt === modelAttempts.length - 1) {
          throw err;
        }
        await new Promise((resolve) => setTimeout(resolve, 450 * (attempt + 1)));
      }
    }

    if (!rawText) {
      if (lastError) throw lastError;
      return NextResponse.json(
        { error: 'The vision service returned an empty response. Please try again.' },
        { status: 502 }
      );
    }

    const analysis = JSON.parse(rawText) as VisionSceneAnalysis;
    const comparison = buildFourModelComparison(analysis, 'gemini-vision-calibrated');

    return NextResponse.json(comparison, { status: 200 });
  } catch (err) {
    const rawMsg = err instanceof Error ? err.message : 'Unexpected server error during classification.';
    let friendly = rawMsg;
    if (/503|UNAVAILABLE|high demand/i.test(rawMsg)) {
      friendly = 'The vision inference service is momentarily busy. Please click Classify Image again.';
    } else if (/API_KEY|PERMISSION_DENIED/i.test(rawMsg)) {
      friendly = 'Vision API key is missing or invalid. Check Settings > Secrets and try again.';
    } else if (rawMsg.startsWith('{')) {
      try {
        const parsed = JSON.parse(rawMsg) as { error?: { message?: string } };
        if (parsed.error?.message) friendly = parsed.error.message;
      } catch {
        // Keep raw message if not JSON
      }
    }
    return NextResponse.json({ error: friendly }, { status: 500 });
  }
}
