const mascots = document.querySelectorAll(".mascot");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
let pointer = null;
let queuedFrame = 0;

function updateEyes() {
  queuedFrame = 0;
  for (const mascot of mascots) {
    const bounds = mascot.getBoundingClientRect();
    if (!pointer || reducedMotion.matches || !bounds.width) {
      mascot.style.removeProperty("--eye-x");
      mascot.style.removeProperty("--eye-y");
      continue;
    }

    const x = pointer.clientX - (bounds.left + bounds.width * .48);
    const y = pointer.clientY - (bounds.top + bounds.height * .39);
    const distance = Math.max(Math.hypot(x, y), bounds.width / 2);
    mascot.style.setProperty("--eye-x", `${(x / distance * 3.2).toFixed(2)}px`);
    mascot.style.setProperty("--eye-y", `${(y / distance * 4.1).toFixed(2)}px`);
  }
}

function queueEyeUpdate() {
  if (!queuedFrame) queuedFrame = requestAnimationFrame(updateEyes);
}

function resetEyes() {
  pointer = null;
  queueEyeUpdate();
}

window.addEventListener("pointermove", (event) => {
  if (event.pointerType !== "mouse" || reducedMotion.matches) return;
  pointer = event;
  queueEyeUpdate();
}, { passive: true });
document.documentElement.addEventListener("pointerleave", resetEyes);
window.addEventListener("blur", resetEyes);
reducedMotion.addEventListener("change", resetEyes);
