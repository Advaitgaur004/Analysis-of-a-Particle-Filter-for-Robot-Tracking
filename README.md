# Particle Filter for Robot Tracking — Interactive

This interactive README runs a simple particle filter simulation directly in the browser. Open this file in a browser (or use GitHub Pages) to interact with sliders and controls. No external libraries required.

Controls
- Particle Count, Motion Noise, Measurement Noise: sliders
- Command: forward distance and turn angle
- Start / Stop / Step / Reset

Note: If your Markdown viewer strips scripts, save this as an .html file or open via a local file server.

<details>
<summary>Quick actions</summary>

- View final report: open `report.html` in a browser.
- Run code locally (Python version): see the "Run the Code Yourself" section below.
</details>

## Interactive Simulation

<div>
    <div style="display:flex;gap:20px;align-items:center;">
        <div>
            <label>Particles: <span id="pcntLabel">500</span></label><br>
            <input id="particles" type="range" min="50" max="2000" value="500">
            <br>
            <label>Motion noise (σ): <span id="motionLabel">0.1</span></label><br>
            <input id="motionNoise" type="range" min="0" max="1" step="0.01" value="0.1">
            <br>
            <label>Measurement noise (σ): <span id="measLabel">0.5</span></label><br>
            <input id="measNoise" type="range" min="0.01" max="2" step="0.01" value="0.5">
            <br><br>
            <label>Command: forward <input id="cmdFwd" type="number" value="1" step="0.1" style="width:60px;"> m</label><br>
            <label>Turn <input id="cmdTurn" type="number" value="10" step="1" style="width:60px;"> °</label>
            <br><br>
            <button id="startBtn">Start</button>
            <button id="stopBtn">Stop</button>
            <button id="stepBtn">Step</button>
            <button id="resetBtn">Reset</button>
        </div>
        <canvas id="pfCanvas" width="700" height="500" style="border:1px solid #ccc;"></canvas>
    </div>
</div>

<script>
/* Minimal, self-contained particle filter demo.
     - 2D plane, known landmarks, robot with noisy motion & measurements.
     - Systematic resampling.
*/
const canvas = document.getElementById('pfCanvas');
const ctx = canvas.getContext('2d');

const pcntSlider = document.getElementById('particles');
const motionSlider = document.getElementById('motionNoise');
const measSlider = document.getElementById('measNoise');
const pcntLabel = document.getElementById('pcntLabel');
const motionLabel = document.getElementById('motionLabel');
const measLabel = document.getElementById('measLabel');
const cmdFwd = document.getElementById('cmdFwd');
const cmdTurn = document.getElementById('cmdTurn');
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const stepBtn = document.getElementById('stepBtn');
const resetBtn = document.getElementById('resetBtn');

pcntSlider.oninput = ()=>{ pcntLabel.textContent = pcntSlider.value; reset(); };
motionSlider.oninput = ()=>{ motionLabel.textContent = motionSlider.value; };
measSlider.oninput = ()=>{ measLabel.textContent = measSlider.value; };

const W = canvas.width, H = canvas.height;
const landmarks = [{x:100,y:100},{x:600,y:80},{x:350,y:420}];

let particles = [];
let weights = [];
let robot = {x:200, y:250, theta:0};
let running = false;
let stepInterval = null;

function randn_bm() {
    // Box-Muller
    let u = 0, v = 0;
    while(u===0) u = Math.random();
    while(v===0) v = Math.random();
    return Math.sqrt(-2.0*Math.log(u)) * Math.cos(2.0*Math.PI*v);
}

function addNoise(v, sigma) { return v + randn_bm()*sigma; }

function initParticles() {
    particles = [];
    weights = [];
    const N = parseInt(pcntSlider.value);
    for(let i=0;i<N;i++){
        particles.push({
            x: Math.random()*W,
            y: Math.random()*H,
            theta: Math.random()*2*Math.PI
        });
        weights.push(1/N);
    }
}

function sense(robot, sigma) {
    return landmarks.map(l => {
        const d = Math.hypot(robot.x - l.x, robot.y - l.y);
        return addNoise(d, sigma);
    });
}

function predict(particles, fwd, turn, sigma) {
    for(const p of particles){
        const noisyFwd = addNoise(fwd, sigma);
        const noisyTurn = addNoise(turn*Math.PI/180, sigma/5);
        p.theta += noisyTurn;
        p.x += noisyFwd * Math.cos(p.theta);
        p.y += noisyFwd * Math.sin(p.theta);
        // keep in bounds
        p.x = (p.x + W) % W;
        p.y = (p.y + H) % H;
    }
}

function computeWeights(particles, measurement, sigma) {
    const var2 = sigma*sigma;
    const N = particles.length;
    const w = new Array(N);
    let sum = 0;
    for(let i=0;i<N;i++){
        const p = particles[i];
        let prob = 1;
        for(const l of landmarks){
            const d = Math.hypot(p.x - l.x, p.y - l.y);
            const diff = d - measurement[landmarks.indexOf(l)];
            prob *= Math.exp(-0.5*(diff*diff)/var2)/(Math.sqrt(2*Math.PI)*sigma);
        }
        w[i] = prob;
        sum += prob;
    }
    if(sum === 0) {
        // uniform
        for(let i=0;i<N;i++) w[i]=1/N;
        return w;
    }
    for(let i=0;i<N;i++) w[i]/=sum;
    return w;
}

function systematicResample(particles, weights) {
    const N = particles.length;
    const positions = new Array(N);
    const newParticles = new Array(N);
    const cumulative = new Array(N);
    cumulative[0] = weights[0];
    for(let i=1;i<N;i++) cumulative[i]=cumulative[i-1]+weights[i];
    const t = Math.random() / N;
    let i=0;
    for(let j=0;j<N;j++){
        const u = t + j/N;
        while(u > cumulative[i]) i++;
        // shallow copy
        newParticles[j] = {...particles[i]};
    }
    return newParticles;
}

function estimate(particles, weights) {
    let x=0,y=0, vx=0,vy=0;
    for(let i=0;i<particles.length;i++){
        x += particles[i].x * weights[i];
        y += particles[i].y * weights[i];
        vx += Math.cos(particles[i].theta)*weights[i];
        vy += Math.sin(particles[i].theta)*weights[i];
    }
    const theta = Math.atan2(vy, vx);
    return {x,y,theta};
}

function step() {
    const fwd = parseFloat(cmdFwd.value);
    const turn = parseFloat(cmdTurn.value);
    const motionSigma = parseFloat(motionSlider.value);
    const measSigma = parseFloat(measSlider.value);

    // robot moves (with noise)
    robot.theta += addNoise(turn*Math.PI/180, motionSigma/5);
    robot.x += addNoise(fwd, motionSigma)*Math.cos(robot.theta);
    robot.y += addNoise(fwd, motionSigma)*Math.sin(robot.theta);
    robot.x = (robot.x + W) % W;
    robot.y = (robot.y + H) % H;

    // measurement
    const measurement = sense(robot, measSigma);

    // predict
    predict(particles, fwd, turn, motionSigma);

    // update weights
    weights = computeWeights(particles, measurement, measSigma);

    // resample
    particles = systematicResample(particles, weights);
    // uniform weights after resample
    weights = new Array(particles.length).fill(1/particles.length);

    draw();
}

function draw() {
    ctx.clearRect(0,0,W,H);
    // landmarks
    for(const l of landmarks){
        ctx.beginPath();
        ctx.fillStyle = 'black';
        ctx.arc(l.x, l.y, 6, 0, Math.PI*2);
        ctx.fill();
    }
    // particles
    ctx.fillStyle = 'rgba(0,0,255,0.6)';
    for(const p of particles){
        ctx.fillRect(p.x-1.5, p.y-1.5, 3,3);
    }
    // estimated pose
    const est = estimate(particles, weights);
    ctx.fillStyle = 'green';
    ctx.beginPath();
    ctx.arc(est.x, est.y, 6, 0, Math.PI*2);
    ctx.fill();
    // robot true
    ctx.fillStyle = 'red';
    ctx.save();
    ctx.translate(robot.x, robot.y);
    ctx.rotate(robot.theta);
    ctx.fillRect(-6,-6,12,12);
    ctx.restore();
}

function reset() {
    robot = {x: Math.random()*W, y: Math.random()*H, theta: Math.random()*2*Math.PI};
    initParticles();
    draw();
}

startBtn.onclick = ()=>{ if(!running){ running = true; stepInterval = setInterval(step, 150); } };
stopBtn.onclick = ()=>{ running = false; if(stepInterval) clearInterval(stepInterval); stepInterval = null; };
stepBtn.onclick = ()=>{ if(!running) step(); };
resetBtn.onclick = ()=>{ reset(); };

reset();
</script>

## How to See Our Work (non-interactive)
1. View the Final Report: open report.html in a browser.
2. Run the original Python:
     - Clone:
         git clone https://github.com/Advaitgaur004/Analysis-of-a-Particle-Filter-for-Robot-Tracking.git
     - Install:
         pip install numpy matplotlib
     - Run:
         python robot_tracking.py

## Summary of Experiments
- Experiment 1 (N): small N (20) is noisy, N=100 reasonable, N=1000 accurate but slower.
- Experiment 2 (Process Noise): underestimating motion noise makes the filter overconfident and can lose track.
- Experiment 3 (Measurement Noise): noisy sensors reduce the filter's ability to correct motion drift.

What we learned
- Tuning noise parameters is crucial.
- Particle impoverishment occurs; systematic resampling reduces it.
- The visual feedback is effective for intuition and debugging.
