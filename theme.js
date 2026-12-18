/* theme before first paint: the saved choice, else Dark */
(function(){
  // never run inside another site's frame (stops a page from overlaying fake buttons on this one)
  if (window.top !== window.self){ document.documentElement.style.display = "none"; throw new Error("framed"); }
  let s = {}; try { s = JSON.parse(localStorage.getItem("sb:settings")) || {}; } catch(e) {}
  const d = document.documentElement.dataset;
  // older saves had palette + mode; the orange-and-blue lamp look is now called OG
  const look = s.look || (s.palette === "lamp" ? "og" : s.palette === "mono" && s.theme === "light" ? "light" : "dark");
  d.look = look; d.palette = look === "og" ? "lamp" : "mono"; d.theme = look === "light" ? "light" : "dark";
  d.night = s.night || "midnight"; d.lamp = s.lamp || "ember";
})();
