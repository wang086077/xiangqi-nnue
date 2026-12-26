// Xiangqi NNUE v43 engine worker: loads WASM engine + embedded weights.
importScripts('engine.js', 'weights-0.js', 'weights-1.js', 'weights-2.js', 'weights-3.js');

let cmd = null;
let ready = (async () => {
  const M = await createEngine();
  // decode gzip+base64 weights
  const b64 = self.WEIGHT_CHUNKS.join('');
  const bin = atob(b64);
  const gz = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) gz[i] = bin.charCodeAt(i);
  let bytes;
  if (typeof DecompressionStream !== 'undefined') {
    const stream = new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  } else {
    throw new Error('浏览器不支持 DecompressionStream，请换用新版 Chrome/Edge/Safari');
  }
  M.FS.writeFile('/v43.nnue', bytes);
  cmd = (s) => M.ccall('xq_cmd', 'string', ['string'], [s]);
  cmd('ucci');
  cmd('setoption name EvalFile value /v43.nnue');
  const r = cmd('isready');
  if (!r.includes('readyok')) throw new Error('引擎初始化失败');
  postMessage({ type: 'ready' });
})();

onmessage = async (e) => {
  const { type, moves, movetime } = e.data;
  try {
    await ready;
    if (type === 'go') {
      cmd('position startpos' + (moves.length ? ' moves ' + moves.join(' ') : ''));
      const out = cmd('go movetime ' + movetime);
      const lines = out.trim().split('\n');
      let best = null, info = '';
      for (const ln of lines) {
        if (ln.startsWith('info depth')) info = ln;
        if (ln.startsWith('bestmove')) best = ln.split(/\s+/)[1];
      }
      postMessage({ type: 'bestmove', move: best, info });
    } else if (type === 'newgame') {
      cmd('ucinewgame');
    }
  } catch (err) {
    postMessage({ type: 'error', message: String(err && err.message || err) });
  }
};
