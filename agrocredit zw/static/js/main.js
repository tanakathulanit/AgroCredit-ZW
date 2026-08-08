/* AgroCredit ZW — Main JS */
document.addEventListener('DOMContentLoaded', function () {

  /* Auto-dismiss flash messages */
  document.querySelectorAll('.flash').forEach(function (el) {
    setTimeout(function () {
      el.style.transition = 'opacity 0.5s ease, max-height 0.5s ease';
      el.style.opacity = '0';
      el.style.maxHeight = '0';
      el.style.overflow = 'hidden';
      setTimeout(function () { el.remove(); }, 500);
    }, 6000);
  });

  /* Animate score gauge on result page */
  var gaugePath = document.querySelector('.gauge-svg path:last-child');
  if (gaugePath) {
    var final = gaugePath.getAttribute('stroke-dasharray');
    gaugePath.setAttribute('stroke-dasharray', '0 283');
    setTimeout(function () {
      gaugePath.style.transition = 'stroke-dasharray 1.2s cubic-bezier(0.4,0,0.2,1)';
      gaugePath.setAttribute('stroke-dasharray', final);
    }, 300);
  }

  /* Animate metric tiles */
  document.querySelectorAll('.metric-tile').forEach(function (tile, i) {
    tile.style.opacity = '0';
    tile.style.transform = 'translateY(12px)';
    setTimeout(function () {
      tile.style.transition = 'opacity 0.4s ease, transform 0.4s ease';
      tile.style.opacity = '1';
      tile.style.transform = 'translateY(0)';
    }, 120 + i * 60);
  });

  /* Animate KPI cards */
  document.querySelectorAll('.kpi-card').forEach(function (card, i) {
    card.style.opacity = '0';
    card.style.transform = 'translateY(10px)';
    setTimeout(function () {
      card.style.transition = 'opacity 0.35s ease, transform 0.35s ease';
      card.style.opacity = '1';
      card.style.transform = 'translateY(0)';
    }, 80 + i * 50);
  });

  /* Disable submit button on form submit to prevent double-submission */
  document.querySelectorAll('form').forEach(function (form) {
    form.addEventListener('submit', function () {
      var btn = form.querySelector('[type="submit"]');
      if (btn) {
        btn.disabled = true;
        var icon = btn.querySelector('i');
        if (icon) { icon.className = 'fas fa-spinner fa-spin'; }
      }
    });
  });
});
