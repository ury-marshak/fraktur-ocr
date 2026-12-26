// Inline this in offline viewers. Limit gesture interception to the scan.
function scanControls(surface, pan, zoom) {
  let previousScale = null;
  function pinch(event, factor) {
    const rect = surface.getBoundingClientRect();
    const x = event.clientX - rect.left, y = event.clientY - rect.top;
    const inside = x >= 0 && y >= 0 && x <= rect.width && y <= rect.height;
    zoom(factor, inside ? x : rect.width / 2, inside ? y : rect.height / 2);
  }
  surface.addEventListener('wheel', event => {
    event.preventDefault();
    const unit = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? surface.clientHeight : 1;
    if (event.ctrlKey) {
      // Chromium/Firefox represent a trackpad pinch as Ctrl+wheel.
      if (previousScale === null) pinch(event, Math.exp(-event.deltaY * unit * .01));
    } else if (previousScale === null) {
      pan(-event.deltaX * unit, -event.deltaY * unit);
    }
  }, {passive:false});
  // Safari delivers cumulative scale since gesturestart, not a wheel delta.
  surface.addEventListener('gesturestart', event => {
    event.preventDefault();
    previousScale = event.scale || 1;
  }, {passive:false});
  surface.addEventListener('gesturechange', event => {
    event.preventDefault();
    if (previousScale !== null && event.scale > 0) {
      pinch(event, event.scale / previousScale);
      previousScale = event.scale;
    }
  }, {passive:false});
  surface.addEventListener('gestureend', event => {
    event.preventDefault();
    previousScale = null;
  }, {passive:false});
  window.addEventListener('blur', () => { previousScale = null; });
}
