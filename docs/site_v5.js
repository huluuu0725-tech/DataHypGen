/* DataHypGen v5: navigation, scroll state and deferred evolution-forest loading. */
(() => {
  "use strict";

  const header = document.getElementById("site-header");
  const menuButton = document.getElementById("v5-menu-btn");
  const nav = document.getElementById("v5-primary-nav");
  const scrim = document.getElementById("v5-scrim");

  if (header) {
    const onScroll = () => header.classList.toggle("scrolled", window.scrollY > 12);
    addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  if (menuButton && nav) {
    const menuLabel = menuButton.querySelector(".v5-menu-label");
    const setMenu = open => {
      menuButton.setAttribute("aria-expanded", String(open));
      nav.classList.toggle("open", open);
      document.body.classList.toggle("menu-open", open);
      if (menuLabel) menuLabel.textContent = open ? "Close" : "Menu";
      if (open) {
        nav.querySelector("a")?.focus();
      } else if (nav.contains(document.activeElement) || document.activeElement === scrim) {
        menuButton.focus({ preventScroll: true });
      }
    };
    menuButton.addEventListener("click", () => setMenu(menuButton.getAttribute("aria-expanded") !== "true"));
    nav.querySelectorAll("a").forEach(link => link.addEventListener("click", () => setMenu(false)));
    scrim?.addEventListener("click", () => setMenu(false));
    addEventListener("keydown", event => {
      if (event.key === "Escape") setMenu(false);
      if (event.key === "Tab" && menuButton.getAttribute("aria-expanded") === "true") {
        const focusables = [menuButton, ...nav.querySelectorAll("a")];
        const first = focusables[0], last = focusables[focusables.length - 1];
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus(); }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus(); }
      }
    });
    matchMedia("(min-width: 941px)").addEventListener("change", event => {
      if (event.matches) setMenu(false);
    });
  }

  /* Scroll spy: highlight the section in the middle of the viewport. */
  const navLinks = [...document.querySelectorAll('#v5-primary-nav a[href^="#"]')];
  const spySections = [...document.querySelectorAll("#overview-film, .v5-page > section[id]")];
  const setActive = id => navLinks.forEach(link => {
    const active = link.getAttribute("href") === "#" + id;
    link.classList.toggle("active", active);
    if (active) link.setAttribute("aria-current", "location");
    else link.removeAttribute("aria-current");
  });
  if (spySections.length) {
    let scheduled = false;
    const update = () => {
      scheduled = false;
      const line = window.innerHeight * 0.38;
      let current = null;
      for (const section of spySections) {
        if (section.getBoundingClientRect().top <= line) current = section;
      }
      const target = current && current.id === "evolution" ? (document.getElementById("forest-details") || current) : current;
      setActive(target ? target.id : "");
    };
    addEventListener("scroll", () => {
      if (!scheduled) {
        scheduled = true;
        requestAnimationFrame(update);
      }
    }, { passive: true });
    update();
  }

  /* Click a film chapter to seek the overview film. */
  const film = document.querySelector(".film-player video");
  document.querySelectorAll("[data-film-time]").forEach(button => {
    button.addEventListener("click", () => {
      if (!film) return;
      film.currentTime = Number(button.dataset.filmTime) || 0;
      film.play().catch(() => {});
      film.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  });

  /* The 9.1 MB evolution dataset is parsed only when the forest is approached. */
  const evolution = document.getElementById("evolution");
  if (!evolution || window.__v5ForestLoaded) return;

  let loading = false;
  const loadScript = src => new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = src;
    script.onload = resolve;
    script.onerror = () => reject(new Error("Failed to load " + src));
    document.body.appendChild(script);
  });
  const loadWordmark = () => {
    if (loading) return;
    loading = true;
    const status = document.getElementById("forest-loading");
    if (status) status.textContent = "Loading the 1,743-node recorded evolution forest…";
    loadScript("global_evolution_data.js")
      .then(() => loadScript("global_evolution.js"))
      .then(() => loadScript("hypothesis_theater.js"))
      .then(() => {
        window.__v5ForestLoaded = true;
        if (status) status.remove();
        const details = document.getElementById("forest-details");
        if (details && !details.open) details.open = true;
      })
      .catch(error => {
        loading = false;
        if (status) status.textContent = "The interactive explorer could not load. Reload the page to try again; the benchmark facts above remain available.";
        console.error(error);
      });
  };

  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(entries => {
      if (entries.some(entry => entry.isIntersecting)) {
        observer.disconnect();
        loadWordmark();
      }
    }, { rootMargin: "900px 0px" });
    observer.observe(evolution);
  } else {
    loadWordmark();
  }
})();
