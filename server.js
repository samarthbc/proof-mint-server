import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import { randomUUID } from 'crypto';
import { createClient } from '@supabase/supabase-js';
import { verifyMessage } from 'ethers';
import { computePhash, hammingDistance, toSignedBigInt, fromSignedBigInt } from './phash.js';

const app = express();
const PORT = process.env.PORT || 4000;

const supabase = process.env.SUPABASE_URL
  ? createClient(process.env.SUPABASE_URL, process.env.SUPABASE_SECRET_KEY)
  : null;
if (!supabase) console.warn('SUPABASE_URL not set — similarity checks disabled');

// generationId → Buffer; evicted after 30 min
const generationCache = new Map();

const ASPECT_DIMENSIONS = {
  '1:1':  { width: 1024, height: 1024 },
  '16:9': { width: 1360, height: 768  },
  '9:16': { width: 768,  height: 1360 },
};

app.use(cors({ origin: 'http://localhost:3000' }));
app.use(express.json());

app.get('/api/health', (_req, res) => {
  res.json({ ok: true });
});

app.post('/api/generate', async (req, res) => {
  const { prompt, seed, aspectRatio = '1:1' } = req.body;
  if (!prompt) return res.status(400).json({ error: 'prompt is required' });

  const usedSeed = (seed != null && seed !== '') ? Number(seed) : Math.floor(Math.random() * 2 ** 32);
  const dims = ASPECT_DIMENSIONS[aspectRatio] ?? ASPECT_DIMENSIONS['1:1'];

  try {
    const hfRes = await fetch(
      'https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell',
      {
        method: 'POST',
        headers: {
          Authorization: `Bearer ${process.env.HUGGING_FACE_TOKEN}`,
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          inputs: prompt,
          parameters: { seed: usedSeed, width: dims.width, height: dims.height },
        }),
      }
    );

    if (!hfRes.ok) {
      const text = await hfRes.text();
      return res.status(502).json({ error: `HF API error: ${text}` });
    }

    const buffer = Buffer.from(await hfRes.arrayBuffer());
    const generationId = randomUUID();
    generationCache.set(generationId, buffer);
    setTimeout(() => generationCache.delete(generationId), 30 * 60 * 1000);

    res.json({ imageBase64: buffer.toString('base64'), seed: usedSeed, generationId });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post('/api/phash', async (req, res) => {
  const { generationId } = req.body;
  if (!generationId) return res.status(400).json({ error: 'generationId is required' });

  const buffer = generationCache.get(generationId);
  if (!buffer) return res.status(404).json({ error: 'Generation not found or expired' });

  try {
    const hash = await computePhash(buffer);
    res.json({ phash: hash.toString() });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get('/api/similarity', async (req, res) => {
  const { phash } = req.query;
  if (!phash) return res.status(400).json({ error: 'phash query param required' });

  if (!supabase) return res.json({ matches: [] });

  try {
    const { data, error } = await supabase
      .from('claims')
      .select('wallet_address, phash, claimed_at, ipfs_cid, prompt');
    if (error) throw error;

    const queryHash = BigInt(phash);
    const matches = (data ?? [])
      .map((row) => {
        const rowHash = fromSignedBigInt(row.phash);
        return { ...row, distance: hammingDistance(queryHash, rowHash) };
      })
      .filter((r) => r.distance <= 10)
      .sort((a, b) => a.distance - b.distance);

    res.json({ matches });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.get('/api/users/:wallet', async (req, res) => {
  if (!supabase) return res.status(503).json({ error: 'Database not configured' });

  const { data, error } = await supabase
    .from('users')
    .select('*')
    .eq('wallet_address', req.params.wallet.toLowerCase())
    .single();

  if (error?.code === 'PGRST116') return res.status(404).json({ error: 'User not found' });
  if (error) return res.status(500).json({ error: error.message });
  res.json(data);
});

app.post('/api/users', async (req, res) => {
  if (!supabase) return res.status(503).json({ error: 'Database not configured' });

  const { walletAddress, username, bio, message, signature } = req.body;
  if (!walletAddress || !username || !message || !signature) {
    return res.status(400).json({ error: 'walletAddress, username, message and signature are required' });
  }

  try {
    const recovered = verifyMessage(message, signature);
    if (recovered.toLowerCase() !== walletAddress.toLowerCase()) {
      return res.status(401).json({ error: 'Signature does not match wallet address' });
    }
  } catch {
    return res.status(401).json({ error: 'Invalid signature' });
  }

  const { data, error } = await supabase
    .from('users')
    .upsert(
      { wallet_address: walletAddress.toLowerCase(), username: username.trim(), bio: bio?.trim() || null },
      { onConflict: 'wallet_address' }
    )
    .select()
    .single();

  if (error?.code === '23505') return res.status(409).json({ error: 'Username already taken' });
  if (error) return res.status(500).json({ error: error.message });
  res.json(data);
});

app.post('/api/pin', async (req, res) => {
  const { generationId } = req.body;
  if (!generationId) return res.status(400).json({ error: 'generationId is required' });

  const buffer = generationCache.get(generationId);
  if (!buffer) return res.status(404).json({ error: 'Generation not found or expired' });

  try {
    const form = new FormData();
    form.append('file', new Blob([buffer], { type: 'image/jpeg' }), 'image.jpg');
    form.append('network', 'public');

    const pinRes = await fetch('https://uploads.pinata.cloud/v3/files', {
      method: 'POST',
      headers: { Authorization: `Bearer ${process.env.PINATA_JWT_SECRET}` },
      body: form,
    });

    if (!pinRes.ok) {
      const text = await pinRes.text();
      return res.status(502).json({ error: `Pinata error: ${text}` });
    }

    const pinData = await pinRes.json();
    const ipfsCID = pinData?.data?.cid;
    if (!ipfsCID) return res.status(502).json({ error: 'Pinata returned no CID', raw: pinData });

    res.json({ ipfsCID });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.post('/api/claims', async (req, res) => {
  if (!supabase) return res.status(503).json({ error: 'Database not configured' });

  const { walletAddress, contentHash, phash, prompt, seed, aspectRatio, ipfsCID, txHash, message, signature } = req.body;
  if (!walletAddress || !contentHash || phash == null || !prompt || seed == null || !ipfsCID || !message || !signature) {
    return res.status(400).json({ error: 'Missing required fields' });
  }

  try {
    const recovered = verifyMessage(message, signature);
    if (recovered.toLowerCase() !== walletAddress.toLowerCase()) {
      return res.status(401).json({ error: 'Signature does not match wallet address' });
    }
  } catch {
    return res.status(401).json({ error: 'Invalid signature' });
  }

  const { data, error } = await supabase
    .from('claims')
    .insert({
      wallet_address: walletAddress.toLowerCase(),
      content_hash: contentHash,
      phash: toSignedBigInt(BigInt(phash)),
      prompt,
      seed: Number(seed),
      aspect_ratio: aspectRatio || '1:1',
      ipfs_cid: ipfsCID,
      tx_hash: txHash || null,
    })
    .select()
    .single();

  if (error?.code === '23505') return res.status(409).json({ error: 'Content already claimed' });
  if (error?.code === '23503') return res.status(409).json({ error: 'Wallet has no profile — set up profile first' });
  if (error) return res.status(500).json({ error: error.message });
  res.json(data);
});

app.get('/api/gallery/:wallet', async (req, res) => {
  if (!supabase) return res.status(503).json({ error: 'Database not configured' });

  const wallet = req.params.wallet.toLowerCase();
  const page = Math.max(1, parseInt(req.query.page) || 1);
  const limit = Math.min(parseInt(req.query.limit) || 20, 50);
  const offset = (page - 1) * limit;

  const { data, error, count } = await supabase
    .from('claims')
    .select('*', { count: 'exact' })
    .eq('wallet_address', wallet)
    .order('claimed_at', { ascending: false })
    .range(offset, offset + limit - 1);

  if (error) return res.status(500).json({ error: error.message });
  res.json({ claims: data ?? [], total: count ?? 0, page, limit });
});

// Image proxy — generates a Pinata signed URL for private file access, then proxies the bytes.
app.get('/api/image/:cid', async (req, res) => {
  const { cid } = req.params;
  if (!cid || !/^[a-zA-Z0-9]{10,}$/.test(cid)) {
    return res.status(400).json({ error: 'Invalid CID' });
  }

  try {
    const gatewayHost = process.env.PINATA_GATEWAY_URL;
    const fileUrl = `https://${gatewayHost}/files/${cid}`;

    const linkRes = await fetch('https://api.pinata.cloud/v3/files/private/download_link', {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${process.env.PINATA_JWT_SECRET}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        url: fileUrl,
        expires: 3600,
        date: Math.floor(Date.now() / 1000),
        method: 'GET',
      }),
    });

    if (!linkRes.ok) {
      const errText = await linkRes.text();
      return res.status(502).json({ error: `Pinata signed URL error: ${errText}` });
    }

    const { data: signedUrl } = await linkRes.json();

    const imgRes = await fetch(signedUrl);
    if (!imgRes.ok) return res.status(404).send('Image unavailable');

    res.set('Content-Type', imgRes.headers.get('content-type') || 'image/jpeg');
    res.set('Cache-Control', 'public, max-age=31536000, immutable');
    res.send(Buffer.from(await imgRes.arrayBuffer()));
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

app.listen(PORT, () => {
  console.log(`proof-mint-api listening on http://localhost:${PORT}`);
});
