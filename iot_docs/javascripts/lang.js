/* EN: persist and apply the EN/中文 choice; generated pages mark blocks with .lang-en / .lang-zh.
   CN: 记住并应用 EN/中文 选择；生成页面用 .lang-en / .lang-zh 标记语言块。 */
(function () {
  "use strict";

  var KEY = "iot-docs-lang";
  var DEFAULT = "en";

  function normalise(value) {
    return value === "zh" || value === "cn" ? "zh" : "en";
  }

  function apply(language) {
    var lang = normalise(language);
    document.documentElement.setAttribute("data-lang", lang);
    try {
      localStorage.setItem(KEY, lang);
    } catch (error) {
      /* private mode: ignore */
    }
    var buttons = document.querySelectorAll("#iot-lang-switch button");
    for (var i = 0; i < buttons.length; i += 1) {
      buttons[i].setAttribute(
        "aria-pressed",
        buttons[i].getAttribute("data-lang") === lang ? "true" : "false"
      );
    }
  }

  function buildSwitch() {
    if (document.getElementById("iot-lang-switch")) {
      return;
    }
    var box = document.createElement("div");
    box.id = "iot-lang-switch";
    box.setAttribute("role", "group");
    box.setAttribute("aria-label", "Documentation language");

    [
      ["en", "EN"],
      ["zh", "中文"],
    ].forEach(function (pair) {
      var button = document.createElement("button");
      button.type = "button";
      button.setAttribute("data-lang", pair[0]);
      button.textContent = pair[1];
      button.addEventListener("click", function () {
        apply(pair[0]);
      });
      box.appendChild(button);
    });

    document.body.appendChild(box);
  }

  var query = new URLSearchParams(window.location.search).get("lang");
  var saved;
  try {
    saved = localStorage.getItem(KEY);
  } catch (error) {
    saved = null;
  }
  apply(query || saved || DEFAULT);

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", function () {
      buildSwitch();
      apply(document.documentElement.getAttribute("data-lang"));
    });
  } else {
    buildSwitch();
    apply(document.documentElement.getAttribute("data-lang"));
  }
})();
