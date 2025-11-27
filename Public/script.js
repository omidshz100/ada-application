// Three.js and Chart.js reinforcement learning demo with multi-episode Q-learning

window.addEventListener('DOMContentLoaded', () => {
  // ----- Constants -----
  const alpha = 0.1;
  const gamma = 0.9;
  const epsilon = 0.2;
  const gridMin = -4;
  const gridMax = 4;
  const maxStepsPerEpisode = 400;
  const actions = ['up', 'down', 'left', 'right'];
  const startPosition = { x: -4, z: -4 };
  const goalPosition = { x: 4, z: 4 };

  // ----- Three.js scene setup -----
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xf0f0f0);

  const camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
  camera.position.set(0, 15, 15);
  camera.lookAt(0, 0, 0);

  const renderer = new THREE.WebGLRenderer({ canvas: document.getElementById('scene'), antialias: true });
  renderer.setSize(window.innerWidth, window.innerHeight);

  const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
  scene.add(ambientLight);
  const directionalLight = new THREE.DirectionalLight(0xffffff, 0.6);
  directionalLight.position.set(10, 10, 10);
  scene.add(directionalLight);

  // Ground plane
  const groundGeometry = new THREE.PlaneGeometry(10, 10, 10, 10);
  const groundMaterial = new THREE.MeshStandardMaterial({ color: 0xdddddd, wireframe: true });
  const ground = new THREE.Mesh(groundGeometry, groundMaterial);
  ground.rotation.x = -Math.PI / 2;
  scene.add(ground);

  // Agent (green cube)
  const agentGeometry = new THREE.BoxGeometry(0.8, 0.8, 0.8);
  const agentMaterial = new THREE.MeshStandardMaterial({ color: 0x00aa00 });
  const agent = new THREE.Mesh(agentGeometry, agentMaterial);
  scene.add(agent);

  // Goal (orange sphere)
  const goalGeometry = new THREE.SphereGeometry(0.5, 32, 32);
  const goalMaterial = new THREE.MeshStandardMaterial({ color: 0xff8800 });
  const goal = new THREE.Mesh(goalGeometry, goalMaterial);
  scene.add(goal);

  // Set static positions
  function resetAgentPosition() {
    agent.position.set(startPosition.x, 0.4, startPosition.z);
  }

  function resetGoalPosition() {
    goal.position.set(goalPosition.x, 0.5, goalPosition.z);
  }

  resetAgentPosition();
  resetGoalPosition();

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  function animate() {
    requestAnimationFrame(animate);
    renderer.render(scene, camera);
  }

  animate();

  // ----- Q-learning helpers -----
  const qTable = {};

  function getStateKey(position) {
    return `${position.x},${position.z}`;
  }

  function ensureState(stateKey) {
    if (!qTable[stateKey]) {
      qTable[stateKey] = { up: 0, down: 0, left: 0, right: 0 };
    }
  }

  function chooseAction(stateKey) {
    ensureState(stateKey);
    if (Math.random() < epsilon) {
      return actions[Math.floor(Math.random() * actions.length)];
    }
    let bestAction = actions[0];
    let bestValue = qTable[stateKey][bestAction];
    for (const action of actions) {
      if (qTable[stateKey][action] > bestValue) {
        bestValue = qTable[stateKey][action];
        bestAction = action;
      }
    }
    return bestAction;
  }

  function getNextPosition(position, action) {
    const next = { ...position };
    if (action === 'up') next.z += 1;
    if (action === 'down') next.z -= 1;
    if (action === 'left') next.x -= 1;
    if (action === 'right') next.x += 1;
    next.x = Math.max(gridMin, Math.min(gridMax, next.x));
    next.z = Math.max(gridMin, Math.min(gridMax, next.z));
    return next;
  }

  function getReward(position) {
    if (position.x === goalPosition.x && position.z === goalPosition.z) {
      return 10;
    }
    return -0.1;
  }

  async function sleep(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
  }

  // ----- Chart.js setup -----
  const chartCtx = document.getElementById('chart').getContext('2d');
  const rewardChart = new Chart(chartCtx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [
        {
          label: 'Reward per Episode',
          data: [],
          borderColor: 'rgba(75, 192, 192, 1)',
          backgroundColor: 'rgba(75, 192, 192, 0.2)',
          tension: 0.3,
          fill: true,
        },
      ],
    },
    options: {
      responsive: true,
      animation: false,
      scales: {
        y: {
          beginAtZero: false,
        },
      },
    },
  });

  function resetChart() {
    rewardChart.data.labels = [];
    rewardChart.data.datasets[0].data = [];
    rewardChart.update();
  }

  // ----- Training loop -----
  let isTraining = false;

  function setAgentPosition(position) {
    agent.position.x = position.x;
    agent.position.z = position.z;
  }

  function isGoal(position) {
    return position.x === goalPosition.x && position.z === goalPosition.z;
  }

  async function runEpisode(stepDelay) {
    let position = { ...startPosition };
    setAgentPosition(position);
    let totalReward = 0;

    for (let step = 0; step < maxStepsPerEpisode; step++) {
      const stateKey = getStateKey(position);
      const action = chooseAction(stateKey);
      const nextPosition = getNextPosition(position, action);
      const nextStateKey = getStateKey(nextPosition);
      const reward = getReward(nextPosition);
      ensureState(stateKey);
      ensureState(nextStateKey);

      const currentQ = qTable[stateKey][action];
      const maxNextQ = Math.max(...Object.values(qTable[nextStateKey]));
      const updatedQ = currentQ + alpha * (reward + gamma * maxNextQ - currentQ);
      qTable[stateKey][action] = updatedQ;

      position = nextPosition;
      setAgentPosition(position);
      totalReward += reward;

      await sleep(stepDelay);
      if (isGoal(position)) {
        break;
      }
    }

    return totalReward;
  }

  async function trainAgent() {
    if (isTraining) return;
    const episodeInput = document.getElementById('episodesInput');
    const speedInput = document.getElementById('speedInput');

    const episodes = Math.max(1, parseInt(episodeInput.value, 10) || 1);
    const stepDelay = Math.max(0, parseInt(speedInput.value, 10) || 0);

    isTraining = true;
    resetChart();
    resetAgentPosition();

    // Clear Q-table for a fresh run
    for (const key of Object.keys(qTable)) {
      delete qTable[key];
    }

    for (let episode = 1; episode <= episodes; episode++) {
      const reward = await runEpisode(stepDelay);
      rewardChart.data.labels.push(`Ep ${episode}`);
      rewardChart.data.datasets[0].data.push(reward);
      rewardChart.update();
    }

    isTraining = false;
  }

  document.getElementById('startBtn').addEventListener('click', () => {
    trainAgent();
  });
});
