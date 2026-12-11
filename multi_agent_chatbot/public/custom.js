// Inject NutriPulse Studio architecture strip & hero banner dynamically
(function () {
  function enhanceNutriPulseUI() {
    const header = document.querySelector("header");
    if (header && !document.getElementById("nutripulse-architecture-bar")) {
      const bar = document.createElement("div");
      bar.id = "nutripulse-architecture-bar";
      bar.innerHTML = `
        <span class="np-pill active">Gemini Multi-Agent</span>
        <span class="np-arrow">&rarr;</span>
        <span class="np-pill">1. Guardrail</span>
        <span class="np-arrow">&rarr;</span>
        <span class="np-pill">2. Meal Planner</span>
        <span class="np-arrow">&rarr;</span>
        <span class="np-pill">3. ChromaDB RAG</span>
        <span class="np-arrow">&rarr;</span>
        <span class="np-pill">4. Exa MCP INR Handoff</span>
      `;
      header.insertAdjacentElement("afterend", bar);
    }

    const firstStarter = document.querySelector('button[id^="starter-"]');
    if (firstStarter && !document.getElementById("nutripulse-hero-banner")) {
      const gridContainer = firstStarter.parentElement;
      if (gridContainer && gridContainer.parentElement) {
        const hero = document.createElement("div");
        hero.id = "nutripulse-hero-banner";
        hero.innerHTML = `
          <h2>NutriPulse Studio &mdash; Gemini Multi-Agent Nutrition Advisor</h2>
          <p>Open the <strong>Settings</strong> icon in the chat bar to adjust your diet, city, prep time, and ₹150 budget filter, or launch a live workflow below.</p>
        `;
        gridContainer.parentElement.insertBefore(hero, gridContainer);
      }
    }
  }

  const observer = new MutationObserver(enhanceNutriPulseUI);
  observer.observe(document.body, { childList: true, subtree: true });
  window.addEventListener("load", enhanceNutriPulseUI);
  setTimeout(enhanceNutriPulseUI, 400);
})();
