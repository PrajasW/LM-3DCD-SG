/* Helpers for the LM-3DCD-SG project page: the slim bar that appears on scroll,
   the section index that follows the reading position, and the light/dark toggle. */
(function () {
  "use strict";

  var root = document.documentElement;
  var STORAGE_KEY = "lm3dcdsg-theme";

  /* ---------------------------------------------------------- theme ----- */

  function isDark() { return root.getAttribute("data-theme") === "dark"; }

  function applyTheme(dark) {
    if (dark) root.setAttribute("data-theme", "dark");
    else root.removeAttribute("data-theme");
    // Every toggle on the page (header and slim bar) shows the same label.
    Array.prototype.forEach.call(document.querySelectorAll("[data-theme-toggle]"), function (btn) {
      btn.textContent = dark ? "\uD83C\uDF19" : "\u2600\uFE0F";  // moon in dark mode, sun in light mode
      btn.setAttribute("aria-label", dark ? "Switch to light theme" : "Switch to dark theme");
    });
  }

  applyTheme(isDark());

  Array.prototype.forEach.call(document.querySelectorAll("[data-theme-toggle]"), function (toggle) {
    toggle.addEventListener("click", function () {
      var next = !isDark();
      try { localStorage.setItem(STORAGE_KEY, next ? "dark" : "light"); } catch (e) {}
      applyTheme(next);
    });
  });

  /* ------------------------------------------------- scroll behaviour --- */

  var bar = document.getElementById("minibar");
  var masthead = document.querySelector(".masthead");
  var links = Array.prototype.slice.call(
    document.querySelectorAll("#mininav a[href^='#']")
  );
  var targets = links
    .map(function (a) { return document.getElementById(a.getAttribute("href").slice(1)); })
    .filter(Boolean);

  function update() {
    // Show the slim bar only once the title block has scrolled away.
    if (bar && masthead) {
      var passed = window.scrollY > masthead.offsetTop + masthead.offsetHeight - 46;
      bar.classList.toggle("show", passed);
    }

    // Highlight the section currently under the bar.
    var best = null, bestTop = -Infinity;
    var probe = window.scrollY + 120;
    targets.forEach(function (el) {
      var top = el.getBoundingClientRect().top + window.scrollY;
      if (top <= probe && top > bestTop) { bestTop = top; best = el; }
    });
    links.forEach(function (a) {
      a.classList.toggle("active", best !== null && a.getAttribute("href") === "#" + best.id);
    });
  }

  var ticking = false;
  function onScroll() {
    if (ticking) return;
    ticking = true;
    window.requestAnimationFrame(function () { update(); ticking = false; });
  }

  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll);
  update();
})();
