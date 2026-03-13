/**
 * SignCLIP Demo — main.js
 * Shared utilities loaded on every page.
 */

(function () {
  "use strict";

  // Highlight the current nav link using the pathname
  document.querySelectorAll(".nav-links a").forEach(function (link) {
    if (link.getAttribute("href") === window.location.pathname) {
      link.classList.add("active");
    }
  });
})();
