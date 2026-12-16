// Copy buttons: data-copy="<id of element>" copies that element's text.
document.querySelectorAll("[data-copy]").forEach(function (button) {
  button.addEventListener("click", async function () {
    const text = document.getElementById(button.dataset.copy).textContent.trim();
    try {
      await navigator.clipboard.writeText(text);
      button.textContent = "Copied";
    } catch (error) {
      button.textContent = "Copy failed";
    }
  });
});

// Countdowns: <span data-countdown="<ISO time>"></span>
function formatRemaining(ms) {
  const total = Math.floor(ms / 1000);
  const d = Math.floor(total / 86400);
  const h = Math.floor((total % 86400) / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const clock = String(m).padStart(2, "0") + "m " + String(s).padStart(2, "0") + "s";
  return d > 0 ? d + "d " + String(h).padStart(2, "0") + "h " + clock : h + "h " + clock;
}

function tickCountdowns() {
  const now = Date.now();
  document.querySelectorAll("[data-countdown]").forEach(function (el) {
    const remaining = Date.parse(el.dataset.countdown) - now;
    el.textContent = remaining > 0 ? "in " + formatRemaining(remaining) : "passed";
  });
}

if (document.querySelector("[data-countdown]")) {
  tickCountdowns();
  setInterval(tickCountdowns, 1000);
}
