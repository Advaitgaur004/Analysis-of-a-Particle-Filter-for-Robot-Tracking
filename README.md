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
