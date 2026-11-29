// Medicine spot editor: drag a box on the camera still; the box is stored as fractions of the
// picture (0-1), so it survives a change of camera resolution. The number fields stay usable
// without JavaScript and are kept in sync both ways.
(function () {
  "use strict";
  var img = document.getElementById("spot-image");
  var box = document.getElementById("spot-box");
  if (!img || !box) { return; }
  var fields = ["x_min", "y_min", "x_max", "y_max"].map(function (k) { return document.getElementById("spot-" + k); });
  var start = null;

  function clamp(v) { return Math.min(1, Math.max(0, v)); }
  function frac(ev) {
    var r = img.getBoundingClientRect();
    var p = ev.touches ? ev.touches[0] : ev;
    return [clamp((p.clientX - r.left) / r.width), clamp((p.clientY - r.top) / r.height)];
  }
  function draw(x0, y0, x1, y1) {
    box.style.display = "block";
    box.style.left = (Math.min(x0, x1) * 100) + "%";
    box.style.top = (Math.min(y0, y1) * 100) + "%";
    box.style.width = (Math.abs(x1 - x0) * 100) + "%";
    box.style.height = (Math.abs(y1 - y0) * 100) + "%";
  }
  function setFields(x0, y0, x1, y1) {
    var v = [Math.min(x0, x1), Math.min(y0, y1), Math.max(x0, x1), Math.max(y0, y1)];
    fields.forEach(function (f, i) { if (f) { f.value = v[i].toFixed(4); } });
  }
  function fromFields() {
    var v = fields.map(function (f) { return f ? parseFloat(f.value) : NaN; });
    if (v.every(function (x) { return !isNaN(x); })) { draw(v[0], v[1], v[2], v[3]); }
  }
  function down(ev) { ev.preventDefault(); start = frac(ev); }
  function move(ev) { if (!start) { return; } var p = frac(ev); draw(start[0], start[1], p[0], p[1]); }
  function up(ev) {
    if (!start) { return; }
    var p = ev.changedTouches ? frac({ touches: ev.changedTouches }) : frac(ev);
    setFields(start[0], start[1], p[0], p[1]);
    draw(start[0], start[1], p[0], p[1]);
    start = null;
  }
  img.addEventListener("mousedown", down);
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", up);
  img.addEventListener("touchstart", down, { passive: false });
  img.addEventListener("touchmove", move, { passive: false });
  img.addEventListener("touchend", up);
  fields.forEach(function (f) { if (f) { f.addEventListener("input", fromFields); } });
  if (img.complete) { fromFields(); } else { img.addEventListener("load", fromFields); }
})();
