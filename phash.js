import sharp from 'sharp';

function dct1d(signal) {
  const N = signal.length;
  const out = new Float64Array(N);
  for (let k = 0; k < N; k++) {
    let sum = 0;
    for (let n = 0; n < N; n++) {
      sum += signal[n] * Math.cos((Math.PI * k * (2 * n + 1)) / (2 * N));
    }
    out[k] = sum * (k === 0 ? Math.sqrt(1 / N) : Math.sqrt(2 / N));
  }
  return out;
}

function dct2d(matrix, N) {
  const rowDCT = matrix.map((row) => dct1d(row));
  const result = Array.from({ length: N }, () => new Float64Array(N));
  for (let c = 0; c < N; c++) {
    const col = rowDCT.map((row) => row[c]);
    const colResult = dct1d(col);
    for (let r = 0; r < N; r++) result[r][c] = colResult[r];
  }
  return result;
}

export async function computePhash(buffer) {
  const SIZE = 32;
  const BLOCK = 8;

  const { data } = await sharp(buffer)
    .resize(SIZE, SIZE)
    .grayscale()
    .raw()
    .toBuffer({ resolveWithObject: true });

  const matrix = [];
  for (let r = 0; r < SIZE; r++) {
    matrix.push(Array.from(data.slice(r * SIZE, (r + 1) * SIZE)));
  }

  const dct = dct2d(matrix, SIZE);

  // 64 coefficients from the top-left 8×8 block
  const coeffs = [];
  for (let r = 0; r < BLOCK; r++) {
    for (let c = 0; c < BLOCK; c++) coeffs.push(dct[r][c]);
  }

  // Mean of 63 AC terms (exclude DC at index 0)
  const mean = coeffs.slice(1).reduce((a, b) => a + b, 0) / 63;

  // 64-bit hash: bit = 1 if coefficient > mean
  let hash = 0n;
  for (let i = 0; i < 64; i++) {
    if (coeffs[i] > mean) hash |= 1n << BigInt(63 - i);
  }

  return hash;
}

export function hammingDistance(a, b) {
  let xor = BigInt(a) ^ BigInt(b);
  let dist = 0;
  while (xor > 0n) {
    dist += Number(xor & 1n);
    xor >>= 1n;
  }
  return dist;
}

// Convert unsigned 64-bit BigInt ↔ signed JS Number for Supabase BIGINT storage.
// Values > 2^53 lose precision as Number; use these only for DB round-trips.
export function toSignedBigInt(n) {
  const MAX = 1n << 63n;
  return n >= MAX ? Number(n - (1n << 64n)) : Number(n);
}

export function fromSignedBigInt(n) {
  return n < 0 ? BigInt(n) + (1n << 64n) : BigInt(n);
}
