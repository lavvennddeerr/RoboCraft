
const bpmElement = document.getElementById("bpm");
const qualityElement = document.getElementById("quality");
const activityElement = document.getElementById("activity");
const statusElement = document.getElementById("status");

const canvas = document.getElementById("heartChart");
const ctx = canvas.getContext("2d");

let readings = [75, 76, 74, 78, 77, 75, 79, 76, 74, 75];

function drawChart() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;

    canvas.width = width * devicePixelRatio;
    canvas.height = height * devicePixelRatio;

    ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const min = 50;
    const max = 120;

    ctx.beginPath();

    readings.forEach((value, index) => {
        const x = index * (width / (readings.length - 1));
        const y = height - ((value - min) / (max - min)) * height;

        if (index === 0) {
            ctx.moveTo(x, y);
        } else {
            ctx.lineTo(x, y);
        }
    });

    ctx.strokeStyle = "#087f8c";
    ctx.lineWidth = 3;
    ctx.stroke();
}

function updateMonitoring() {
    const bpm = Math.floor(Math.random() * 11) + 70;

    bpmElement.textContent = bpm;

    qualityElement.textContent = "Good";
    activityElement.textContent = "Resting";
    statusElement.textContent = "Monitoring";

    readings.push(bpm);
    readings.shift();

    drawChart();
}

function simulateAlert() {
    statusElement.textContent = "Alert";
    qualityElement.textContent = "Good";

    const alertBox = document.getElementById("alertBox");

    alertBox.classList.add("warning");

    document.getElementById("alertTitle").textContent =
        "Simulation Alert";

    document.getElementById("alertMessage").textContent =
        "A simulated alert has been triggered. Please review the event.";

    document.getElementById("simulateBtn").disabled = true;
}

function resetSystem() {
    statusElement.textContent = "Monitoring";

    const alertBox = document.getElementById("alertBox");
    alertBox.classList.remove("warning");

    document.getElementById("alertTitle").textContent =
        "System Monitoring";

    document.getElementById("alertMessage").textContent =
        "No simulated emergency alert is active.";

    document.getElementById("simulateBtn").disabled = false;
}

drawChart();

setInterval(updateMonitoring, 2000);
