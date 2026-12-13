// Offline B570 replay. Bind only to loopback, use a dummy worker and synthetic
// headers. The first job measures complete scans, the rest exercise cancellation
// and the last remains active until enough wire proofs have been collected.
import { spawn, spawnSync } from 'node:child_process';
import { once } from 'node:events';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:net';
import { dirname, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

if (!process.argv[2]) throw Error('usage: node tools/xe2_replay.mjs <miner> [scans] [--historical]');
const exe = resolve(process.argv[2]);
const verifier = fileURLToPath(new URL('../rust/cp-proof-ffi/target/release/examples/verify_replay' +
    (process.platform === 'win32' ? '.exe' : ''), import.meta.url));
const scans = Number(process.argv[3] ?? 4);
const historical = process.argv[4] === '--historical';
if (process.argv[4] && !historical) throw Error('unknown replay option');
if (!Number.isInteger(scans) || scans < 1 || scans > 100) throw Error('expected 1..100 scans');
const sha256 = p => createHash('sha256').update(readFileSync(p)).digest('hex');
const minerHash = sha256(exe);
const verifierHash = sha256(verifier);

const server = createServer();
server.listen(0, '127.0.0.1');
await once(server, 'listening');
const endpoint = 'stratum+tcp://127.0.0.1:' + server.address().port;
const env = { ...process.env };
for (const key of Object.keys(env))
    if (/^(ARC_|CASE5_|CP_OCL_|CP_ONEDNN_)/i.test(key)) delete env[key];
Object.assign(env, { CP_ONEDNN_PANEL_TRACE: '1', CP_OCL_QUEUE_PROFILING: '1',
    CASE5_DEBUG_RA: '1', CASE5_DEBUG_LAUNCH: '1' });
const miner = spawn(exe, ['--devices', '0', '--pool', endpoint, '--wallet', 'prl1loopback',
    '--worker', 'offline', '--verify', '--no-igcl'], { cwd: dirname(exe), windowsHide: true, env });
const delays = historical ? [] : [1133, 757, 1259, 689, 1087, 907, 817, 1357];
const panels = [], preparations = [], switches = [], proofs = [], jobs = new Map(), shapes = [];
const tail = [];
let socket, timer, timeout, waiting, current, width, height, complete = 0, verified = 0;
let started = 0, elapsed = 0, stale = 0, dropped = 0, major = 'unknown', strip = false, done = false;
let hardAttempts = 0, hardProofs = 0;
const send = obj => socket.write(JSON.stringify(obj) + '\n');
function notify(index) {
    const header = Buffer.alloc(76);
    header.writeUInt32LE(1);
    header.write('ARC-REPLAY', 4);
    header.writeUInt32LE(index, 40);
    header.writeUInt32LE(1700000000 + index, 68);
    // The optional final job uses the unscaled target observed on B570
    // jobs through height 155769. All headers are synthetic.
    const hard = historical && index > delays.length;
    const bits = hard ? 0x1a07fff8 : index ? 0x1b400000 : 0x14010000;
    header.writeUInt32LE(bits, 72);
    const target = (BigInt(bits & 0xffffff) << BigInt(8 * ((bits >>> 24) - 3)));
    const job_id = 'offline_' + index;
    jobs.set(job_id, header);
    waiting = { job_id, index, hard, time: performance.now() };
    send({ id: null, method: 'mining.notify', params: {
        job_id, header: header.toString('hex'), target: target.toString(16).padStart(64, '0'),
        height: 155000 + index, cert_version: 3
    } });
}

function stats(a) {
    if (!a.length) throw Error('empty sample');
    const sorted = [...a].sort((x, y) => x - y);
    const q = p => Number(sorted[Math.floor((sorted.length - 1) * p)].toFixed(6));
    return { n: a.length, p25: q(.25), median: q(.5), p75: q(.75), max: q(1) };
}

try {
    await new Promise((ok, fail) => {
        function guarded(fn) {
            return (...args) => { if (!done) try { fn(...args); } catch (e) { fail(e); } };
        }
        timeout = setTimeout(() => fail(Error('replay timed out')), historical ? 3600000 : 180000);
        miner.on('error', fail);
        miner.on('exit', code => { if (!done) fail(Error('miner exited ' + code)); });
        server.on('connection', guarded(s => {
            if (socket) { s.destroy(); throw Error('unexpected extra connection'); }
            socket = s;
            socket.setNoDelay(true);
            socket.on('error', fail);
            createInterface({ input: socket }).on('line', guarded(line => {
                const { id, method, params } = JSON.parse(line);
                if (method === 'mining.authorize') {
                    send({ id, result: true, error: null, type: 'v2' });
                    notify(0);
                } else if (method === 'mining.submit') {
                    if (!jobs.has(params.job_id)) throw Error('unknown job');
                    if (params.job_id !== current?.job_id || waiting) stale++;
                    else if (current.hard) hardProofs++;
                    proofs.push(jobs.get(params.job_id).toString('base64') + ' ' + params.plain_proof);
                    send({ id, result: true, error: null });
                    if (current?.index > delays.length && (historical ? hardProofs > 0 : proofs.length >= 12)) ok();
                }
            }));
        }));
        const observe = guarded(line => {
            tail.push(line);
            if (tail.length > 15) tail.shift();
            if (/verify failed|proof build failed|backend or resource failure/i.test(line)) throw Error(line);
            if (line.includes('verify OK')) verified++;
            if (line.includes('stale share')) dropped++;
            if (line.includes('from Xe2 strip8')) strip = true;
            let m;
            if ((m = line.match(/word-major fold: (\w+)/))) major = m[1];
            if ((m = line.match(/period batch: row=(\d+) col=(\d+)/)) && !height) {
                height = +m[1]; width = +m[2];
                shapes.push([height, width]);
            }
            if ((m = line.match(/B570 auto panel: (\d+)x(\d+)/))) shapes.push([+m[1], +m[2]]);
            if ((m = line.match(/mining (?:queued )?job=(offline_\d+)/))) {
                if (m[1] !== waiting?.job_id) throw Error('unexpected job start: ' + line);
                current = waiting;
                waiting = null;
                if (current.index) {
                    switches.push(performance.now() - current.time);
                    if (current.index <= delays.length) {
                        timer = setTimeout(guarded(() => notify(current.index + 1)), delays[current.index - 1]);
                    }
                }
            }
            if (current?.hard && line.includes('attempt timing:')) {
                ++hardAttempts;
                if (hardAttempts % 32 === 0) console.error('Historical target, attempts:', hardAttempts);
                if (hardAttempts > 768) throw Error('no historical-target proof within the scan budget');
            }
            if (current?.index !== 0 || waiting) return;
            if (line.includes('committed A ') && !started) started = performance.now();
            if ((m = line.match(/panel-trace\] tr=(\d+) tc=(\d+) gpu_start=(\d+) gpu_end=(\d+)/))) {
                panels.push([+m[1], +m[2], Number(BigInt(m[4]) - BigInt(m[3])) / 1e6]);
            }
            if ((m = line.match(/noisy_a_packed gpu_start=(\d+) gpu_end=(\d+)/)))
                preparations.push(Number(BigInt(m[2]) - BigInt(m[1])) / 1e6);
            if (line.includes('attempt timing:') && ++complete === scans) elapsed = performance.now() - started;
            // stdout and stderr can arrive in either order.
            if (complete === scans && panels.length === scans * 8192 ** 2 / (width * height)
                    && preparations.length === scans) notify(1);
        });
        for (const stream of [miner.stdout, miner.stderr]) createInterface({ input: stream }).on('line', observe);
    });
} catch (e) {
    console.error(tail.join('\n'));
    throw e;
} finally {
    done = true;
    clearTimeout(timer);
    clearTimeout(timeout);
    if (miner.exitCode === null && miner.pid) miner.kill();
    socket?.destroy();
    server.close();
}

const n = 8192 * 8192 / (width * height);
if (!started || !Number.isInteger(n) || panels.length !== n * scans || preparations.length !== scans)
    throw Error('incomplete profiling, panels=' + panels.length + ', preparations=' + preparations.length);
for (let i = 0; i < panels.length; ++i) {
    const [r, c, time] = panels[i];
    const expected = i % n;
    if (r !== Math.floor(expected * width / 8192) * height || c !== expected * width % 8192 || time <= 0)
        throw Error('missing, reordered or repeated panel ' + i);
}
const validate = input => spawnSync(verifier, [], { input, encoding: 'utf8', windowsHide: true });
const check = validate(proofs.join('\n') + '\n');
if (check.status !== 0 || Number(check.stdout) !== proofs.length) throw Error('wire verification: ' + check.stderr);
const [header, submission] = proofs[0].split(' ');
const wrong = Buffer.from(header, 'base64');
wrong[17] ^= 1;
if (validate(wrong.toString('base64') + ' ' + submission + '\n').status !== 1)
    throw Error('the negative verification control did not reject the altered header');
const panel = stats(panels.map(v => v[2]));
console.log(JSON.stringify({
    minerHash, verifierHash, scans, shapes, major, strip, panel_ms: panel, packed_A_ms: stats(preparations),
    kernel_TMAC_s: width * height * 1048576 / panel.median / 1e9,
    shared_wall_TMAC_s: scans * 2 ** 46 / elapsed / 1e9,
    notify_to_start_ms: stats(switches), verified_by_miner: verified,
    wire_proofs_verified: proofs.length, crossed_notify: stale, stale_dropped: dropped,
    changed_header_rejected: true, historical_target_proofs: hardProofs, historical_attempts: hardAttempts
}, null, 2));
