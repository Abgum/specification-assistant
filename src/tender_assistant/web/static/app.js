// Convenience only: every form and link also works without this file.

// Model calls take seconds. Show that the click was received and prevent a second, paid one.
document.addEventListener("submit", (event) => {
  const button = event.target.querySelector("button[data-busy]");
  if (!button) return;
  button.dataset.label = button.textContent;
  button.textContent = button.dataset.busy;
  button.setAttribute("aria-busy", "true");
  button.disabled = true;
});

// Coming back with the browser's back button must not show a button that is still busy.
window.addEventListener("pageshow", () => {
  for (const button of document.querySelectorAll("button[aria-busy]")) {
    button.textContent = button.dataset.label;
    button.removeAttribute("aria-busy");
    button.disabled = false;
  }
});

// Enter sends the question, Shift+Enter starts a new line.
const question = document.querySelector("#question");
question?.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  question.form.requestSubmit();
});

// An example only fills the box: sending costs money, so that stays a separate step.
for (const example of document.querySelectorAll("[data-example]")) {
  example.addEventListener("click", () => {
    question.value = example.textContent.trim();
    question.focus();
  });
}

for (const input of document.querySelectorAll(".drop input")) {
  input.addEventListener("change", () => {
    const name = input.closest(".drop").querySelector("strong");
    name.textContent = input.files[0]?.name ?? name.dataset.empty;
  });
}

// Comparison: show one kind of change, open or close all of them.
const filters = document.querySelectorAll("[data-filter]");
for (const filter of filters) {
  filter.addEventListener("click", () => {
    for (const other of filters) other.setAttribute("aria-pressed", String(other === filter));
    const kind = filter.dataset.filter;
    for (const article of document.querySelectorAll(".article")) {
      const rows = [...article.querySelectorAll("[data-kind]")];
      for (const row of rows) row.hidden = kind !== "all" && row.dataset.kind !== kind;
      article.hidden = rows.every((row) => row.hidden);
    }
  });
}
// The overview links to an article that a filter may be hiding.
for (const link of document.querySelectorAll(".map a")) {
  link.addEventListener("click", () => document.querySelector('[data-filter="all"]')?.click());
}
const toggle = document.querySelector("[data-toggle-all]");
toggle?.addEventListener("click", () => {
  const open = toggle.getAttribute("aria-expanded") !== "true";
  for (const row of document.querySelectorAll(".article details")) row.open = open;
  toggle.setAttribute("aria-expanded", String(open));
  toggle.textContent = open ? "Hepsini kapat" : "Hepsini aç";
});

// On a phone the menu scrolls sideways; bring the current section into view.
const current = document.querySelector(".side [aria-current]");
if (current) current.closest("ul").scrollLeft = current.offsetLeft - 48;
