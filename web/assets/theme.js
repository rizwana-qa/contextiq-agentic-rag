/* Applies the saved or system colour theme before the page paints. */
(function () {
  "use strict";
  var saved = null;
  try { saved = window.localStorage.getItem("theme"); } catch (error) { saved = null; }
  var prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  var theme = saved === "dark" || saved === "light" ? saved : (prefersDark ? "dark" : "light");
  document.documentElement.setAttribute("data-theme", theme);
}());
