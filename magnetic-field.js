(function () {
  var canvas = document.getElementById("dot-field");
  if (!canvas || !canvas.getContext) return;

  var ctx = canvas.getContext("2d");
  var modeToggle = document.getElementById("mode-toggle");
  var fieldDots = [];
  var layers = [];
  var embedCloud = [];
  var tokens = [];
  var transformer = null;
  var cursorTokens = [];
  var mouse = { x: -9999, y: -9999, active: false };
  var width = 0;
  var height = 0;
  var scrollY = 0;
  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var linkDistance = 118;
  var magnetRadius = 160;
  var startTime = 0;
  var lastTokenSpawn = 0;
  var layerNames = ["embed", "attn", "ffn", "logits"];
  var tokenWords = ["query", "key", "value", "mask", "cls", "attn", "soft", "max"];

  function isLightMode() {
    return modeToggle && modeToggle.checked;
  }

  function makePoint(x, y, extra) {
    var point = {
      baseX: x,
      baseY: y,
      ox: x,
      oy: y,
      x: x,
      y: y
    };
    if (extra) {
      for (var key in extra) {
        if (Object.prototype.hasOwnProperty.call(extra, key)) point[key] = extra[key];
      }
    }
    return point;
  }

  function magnetize(point) {
    var dx = mouse.x - point.ox;
    var dy = mouse.y - point.oy;
    var dist = Math.sqrt(dx * dx + dy * dy) || 1;
    var pull = 0;

    if (mouse.active && dist < magnetRadius && !reduceMotion) {
      pull = (1 - dist / magnetRadius) * 28;
    }

    var tx = point.ox + (dx / dist) * pull;
    var ty = point.oy + (dy / dist) * pull;
    point.x += (tx - point.x) * 0.12;
    point.y += (ty - point.y) * 0.12;
  }

  function nearPoint(point) {
    var dx = mouse.x - point.x;
    var dy = mouse.y - point.y;
    return mouse.active && Math.sqrt(dx * dx + dy * dy) < magnetRadius;
  }

  function resize() {
    width = window.innerWidth;
    height = window.innerHeight;
    canvas.width = width;
    canvas.height = height;
    seedScene();
  }

  function seedScene() {
    var i;
    var count = Math.max(36, Math.floor((width * height) / 22000));
    var compact = width < 860;
    var netX = compact ? width * 0.58 : width * 0.7;
    var netY = compact ? height * 0.18 : height * 0.16;
    var layerGap = compact ? 48 : 68;
    var nodeGap = compact ? 24 : 32;
    var layerCount = 4;
    var nodesPerLayer = compact ? 4 : 5;

    fieldDots = [];
    layers = [];
    embedCloud = [];
    tokens = [];
    cursorTokens = [];

    for (i = 0; i < count; i += 1) {
      fieldDots.push(makePoint(Math.random() * width, Math.random() * height));
    }

    for (var layer = 0; layer < layerCount; layer += 1) {
      var nodes = [];
      var lx = netX + layer * layerGap;
      for (var n = 0; n < nodesPerLayer; n += 1) {
        var ny = netY + n * nodeGap + (layer % 2 === 0 ? 0 : nodeGap * 0.35);
        nodes.push(makePoint(lx, ny, { layer: layer, index: n }));
      }
      layers.push({
        name: layerNames[layer],
        x: lx,
        nodes: nodes
      });
    }

    var cloudX = compact ? width * 0.78 : width * 0.86;
    var cloudY = compact ? height * 0.62 : height * 0.58;
    for (i = 0; i < 16; i += 1) {
      var cluster = i < 9 ? 0 : 1;
      var cx = cloudX + (cluster === 0 ? -16 : 18);
      var cy = cloudY + (cluster === 0 ? -8 : 14);
      embedCloud.push(makePoint(
        cx + (Math.random() - 0.5) * 34,
        cy + (Math.random() - 0.5) * 28,
        { cluster: cluster }
      ));
    }

    transformer = {
      baseX: compact ? width * 0.52 : width * 0.66,
      baseY: compact ? height * 0.42 : height * 0.4,
      x: compact ? width * 0.52 : width * 0.66,
      y: compact ? height * 0.42 : height * 0.4,
      w: compact ? 118 : 148,
      h: compact ? 132 : 156
    };

    for (i = 0; i < tokenWords.length; i += 1) {
      tokens.push({
        text: tokenWords[i],
        offset: i / tokenWords.length
      });
    }
  }

  function applyParallax(active) {
    var layerShift = active ? scrollY * 0.08 : 0;
    var blockShift = active ? scrollY * 0.15 : 0;
    var cloudShift = active ? scrollY * 0.24 : 0;
    var i;
    var l;
    var n;

    for (i = 0; i < fieldDots.length; i += 1) {
      fieldDots[i].ox = fieldDots[i].baseX;
      fieldDots[i].oy = fieldDots[i].baseY;
    }
    for (l = 0; l < layers.length; l += 1) {
      for (n = 0; n < layers[l].nodes.length; n += 1) {
        layers[l].nodes[n].ox = layers[l].nodes[n].baseX;
        layers[l].nodes[n].oy = layers[l].nodes[n].baseY - layerShift;
      }
    }
    for (i = 0; i < embedCloud.length; i += 1) {
      embedCloud[i].ox = embedCloud[i].baseX;
      embedCloud[i].oy = embedCloud[i].baseY - cloudShift;
    }
    if (transformer) {
      transformer.x = transformer.baseX;
      transformer.y = transformer.baseY - blockShift;
    }
  }

  function eachMagnetPoint(fn) {
    var i;
    var l;
    var n;
    for (i = 0; i < fieldDots.length; i += 1) fn(fieldDots[i]);
    for (l = 0; l < layers.length; l += 1) {
      for (n = 0; n < layers[l].nodes.length; n += 1) fn(layers[l].nodes[n]);
    }
    for (i = 0; i < embedCloud.length; i += 1) fn(embedCloud[i]);
  }

  function drawAttentionArc(a, b, weight, color, hot) {
    var mx = (a.x + b.x) / 2;
    var my = (a.y + b.y) / 2 - 18 - weight * 26;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.quadraticCurveTo(mx, my, b.x, b.y);
    ctx.strokeStyle = "rgba(" + color + ", " + (hot ? 0.4 + weight * 0.4 : 0.18 + weight * 0.32) + ")";
    ctx.lineWidth = hot ? 1 + weight * 1.4 : 0.7 + weight;
    ctx.stroke();
  }

  function drawTransformer(color, t) {
    if (!transformer) return;
    var x = transformer.x;
    var y = transformer.y;
    var w = transformer.w;
    var h = transformer.h;
    var bands = ["Multi-Head Attn", "Add & Norm", "Feed Forward", "Add & Norm"];
    var bandH = (h - 18) / bands.length;
    var i;

    ctx.strokeStyle = "rgba(" + color + ", 0.38)";
    ctx.lineWidth = 1.1;
    ctx.strokeRect(x, y, w, h);
    ctx.strokeRect(x + 4, y + 4, w - 8, h - 8);

    ctx.font = "9px Segoe UI, sans-serif";
    ctx.fillStyle = "rgba(" + color + ", 0.52)";
    ctx.fillText("Transformer", x + 8, y - 6);

    for (i = 0; i < bands.length; i += 1) {
      var by = y + 10 + i * bandH;
      ctx.strokeStyle = "rgba(" + color + ", 0.26)";
      ctx.strokeRect(x + 10, by, w - 20, bandH - 6);
      ctx.fillStyle = "rgba(" + color + ", 0.46)";
      ctx.fillText(bands[i], x + 16, by + bandH / 2);

      if (!reduceMotion) {
        var pulse = (Math.sin(t * 1.4 + i) + 1) / 2;
        ctx.fillStyle = "rgba(" + color + ", " + (0.08 + pulse * 0.12) + ")";
        ctx.fillRect(x + 10, by, (w - 20) * pulse, bandH - 6);
      }
    }
  }

  function drawTokenStream(color, hotColor, t) {
    if (!transformer) return;
    var streamX = transformer.x + transformer.w + 18;
    var top = transformer.y - 8;
    var span = transformer.h + 24;
    var i;

    ctx.strokeStyle = "rgba(" + color + ", 0.14)";
    ctx.beginPath();
    ctx.moveTo(streamX + 16, top);
    ctx.lineTo(streamX + 16, top + span);
    ctx.stroke();

    for (i = 0; i < tokens.length; i += 1) {
      var travel = reduceMotion ? tokens[i].offset : (tokens[i].offset + t * 0.08) % 1;
      var ty = top + travel * span;
      var glow = mouse.active && Math.abs(mouse.y - ty) < magnetRadius && Math.abs(mouse.x - streamX) < magnetRadius;
      ctx.font = "8px Segoe UI, sans-serif";
      ctx.fillStyle = "rgba(" + (glow ? hotColor : color) + ", " + (glow ? 0.9 : 0.58) + ")";
      ctx.fillText(tokens[i].text, streamX, ty);
    }
  }

  function spawnCursorToken(now) {
    if (!layers.length || now - lastTokenSpawn < 650) return;
    lastTokenSpawn = now;
    var path = [];
    var l;
    for (l = 0; l < layers.length; l += 1) {
      var nodes = layers[l].nodes;
      var pick = nodes[Math.floor(Math.random() * nodes.length)];
      path.push(pick);
    }
    cursorTokens.push({
      born: now,
      path: path,
      outX: mouse.x,
      outY: mouse.y
    });
    if (cursorTokens.length > 6) cursorTokens.shift();
  }

  function tokenPosition(token, now) {
    var age = (now - token.born) / 1000;
    var hop = 0.38;
    var totalHops = token.path.length;
    if (age < totalHops * hop) {
      var idx = Math.min(totalHops - 1, Math.floor(age / hop));
      var local = (age - idx * hop) / hop;
      var from = idx === 0 ? { x: token.outX, y: token.outY } : token.path[idx - 1];
      var to = token.path[idx];
      return {
        x: from.x + (to.x - from.x) * local,
        y: from.y + (to.y - from.y) * local,
        label: idx === 0 ? "in" : "tok",
        done: false
      };
    }
    var back = Math.min(1, (age - totalHops * hop) / 0.7);
    var last = token.path[token.path.length - 1];
    return {
      x: last.x + (token.outX - last.x) * back,
      y: last.y + (token.outY - last.y) * back,
      label: "out",
      done: back >= 1
    };
  }

  function draw() {
    var now = performance.now();
    if (!startTime) startTime = now;
    ctx.clearRect(0, 0, width, height);

    var light = isLightMode();
    var dotColor = light ? "15, 118, 110" : "60, 240, 255";
    var lineColor = light ? "15, 118, 110" : "94, 234, 212";
    var hotColor = light ? "194, 65, 12" : "255, 79, 216";
    var t = (now - startTime) / 1000;
    var i;
    var a;
    var b;
    var l;
    var n;
    applyParallax(!reduceMotion);
    eachMagnetPoint(magnetize);

    drawTransformer(lineColor, t);
    drawTokenStream(dotColor, hotColor, t);

    if (embedCloud.length) {
      var minX = embedCloud[0].x;
      var maxX = embedCloud[0].x;
      var minY = embedCloud[0].y;
      var maxY = embedCloud[0].y;
      for (i = 1; i < embedCloud.length; i += 1) {
        minX = Math.min(minX, embedCloud[i].x);
        maxX = Math.max(maxX, embedCloud[i].x);
        minY = Math.min(minY, embedCloud[i].y);
        maxY = Math.max(maxY, embedCloud[i].y);
      }
      ctx.strokeStyle = "rgba(" + lineColor + ", 0.16)";
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      ctx.ellipse((minX + maxX) / 2, (minY + maxY) / 2, (maxX - minX) / 2 + 10, (maxY - minY) / 2 + 8, 0, 0, Math.PI * 2);
      ctx.stroke();
      ctx.font = "8px Segoe UI, sans-serif";
      ctx.fillStyle = "rgba(" + dotColor + ", 0.5)";
      ctx.fillText("embedding space", minX, minY - 8);
    }

    for (i = 0; i < fieldDots.length; i += 1) {
      for (var j = i + 1; j < fieldDots.length; j += 1) {
        var ddx = fieldDots[i].x - fieldDots[j].x;
        var ddy = fieldDots[i].y - fieldDots[j].y;
        var gap = Math.sqrt(ddx * ddx + ddy * ddy);
        if (gap > linkDistance) continue;

        var midX = (fieldDots[i].x + fieldDots[j].x) / 2;
        var midY = (fieldDots[i].y + fieldDots[j].y) / 2;
        var md = Math.sqrt((mouse.x - midX) * (mouse.x - midX) + (mouse.y - midY) * (mouse.y - midY));
        var near = mouse.active && md < magnetRadius;
        var alpha = (1 - gap / linkDistance) * (near ? 0.42 : 0.1);

        ctx.beginPath();
        ctx.strokeStyle = "rgba(" + (near ? hotColor : lineColor) + ", " + alpha + ")";
        ctx.lineWidth = near ? 1.1 : 0.6;
        ctx.moveTo(fieldDots[i].x, fieldDots[i].y);
        ctx.lineTo(fieldDots[j].x, fieldDots[j].y);
        ctx.stroke();
      }
    }

    for (l = 0; l < layers.length - 1; l += 1) {
      for (a = 0; a < layers[l].nodes.length; a += 1) {
        for (b = 0; b < layers[l + 1].nodes.length; b += 1) {
          var from = layers[l].nodes[a];
          var to = layers[l + 1].nodes[b];
          var weight = 0.25 + ((a * 3 + b * 5 + l) % 7) / 10;
          var hot = nearPoint(from) || nearPoint(to);
          ctx.beginPath();
          ctx.strokeStyle = "rgba(" + (hot ? hotColor : lineColor) + ", " + (hot ? 0.3 + weight * 0.3 : 0.14 + weight * 0.2) + ")";
          ctx.lineWidth = hot ? 1.1 : 0.6;
          ctx.moveTo(from.x, from.y);
          ctx.lineTo(to.x, to.y);
          ctx.stroke();
        }
      }
    }

    if (layers.length > 1) {
      var attn = layers[1].nodes;
      for (a = 0; a < attn.length; a += 1) {
        for (b = a + 1; b < attn.length; b += 1) {
          var attnWeight = 0.3 + ((a * 7 + b * 3) % 6) / 8;
          if (!reduceMotion) attnWeight = Math.min(0.95, attnWeight + Math.sin(t * 1.3 + a + b) * 0.12);
          drawAttentionArc(attn[a], attn[b], attnWeight, nearPoint(attn[a]) || nearPoint(attn[b]) ? hotColor : lineColor, nearPoint(attn[a]) || nearPoint(attn[b]));
        }
      }
    }

    for (l = 0; l < layers.length; l += 1) {
      ctx.font = "8px Segoe UI, sans-serif";
      ctx.fillStyle = "rgba(" + dotColor + ", 0.58)";
      ctx.fillText(layers[l].name, layers[l].nodes[0].x - 12, layers[l].nodes[0].oy - 16);

      for (n = 0; n < layers[l].nodes.length; n += 1) {
        var node = layers[l].nodes[n];
        var glow = nearPoint(node);
        ctx.beginPath();
        ctx.strokeStyle = "rgba(" + (glow ? hotColor : dotColor) + ", " + (glow ? 0.85 : 0.4) + ")";
        ctx.lineWidth = 0.8;
        ctx.arc(node.x, node.y, glow ? 7 : 5.8, 0, Math.PI * 2);
        ctx.stroke();
        ctx.beginPath();
        ctx.fillStyle = "rgba(" + (glow ? hotColor : dotColor) + ", " + (glow ? 0.95 : 0.55) + ")";
        ctx.shadowColor = glow ? "rgba(" + hotColor + ", 0.8)" : "transparent";
        ctx.shadowBlur = glow ? 12 : 0;
        ctx.arc(node.x, node.y, glow ? 2.6 : 2, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;
      }
    }

    for (i = 0; i < embedCloud.length; i += 1) {
      var ep = embedCloud[i];
      var eglow = nearPoint(ep);
      ctx.beginPath();
      ctx.fillStyle = "rgba(" + (eglow ? hotColor : dotColor) + ", " + (eglow ? 0.9 : 0.4) + ")";
      ctx.arc(ep.x, ep.y, eglow ? 2.4 : 1.5, 0, Math.PI * 2);
      ctx.fill();
    }

    for (i = 0; i < fieldDots.length; i += 1) {
      var p = fieldDots[i];
      var pglow = nearPoint(p);
      ctx.beginPath();
      ctx.fillStyle = "rgba(" + (pglow ? hotColor : dotColor) + ", " + (pglow ? 0.9 : 0.32) + ")";
      ctx.shadowColor = pglow ? "rgba(" + hotColor + ", 0.8)" : "transparent";
      ctx.shadowBlur = pglow ? 12 : 0;
      ctx.arc(p.x, p.y, pglow ? 2.4 : 1.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.shadowBlur = 0;
    }

    for (i = cursorTokens.length - 1; i >= 0; i -= 1) {
        var pos = tokenPosition(cursorTokens[i], now);
        if (pos.done) {
          cursorTokens.splice(i, 1);
          continue;
        }
        ctx.beginPath();
        ctx.fillStyle = "rgba(" + hotColor + ", 0.9)";
        ctx.shadowColor = "rgba(" + hotColor + ", 0.8)";
        ctx.shadowBlur = 10;
        ctx.arc(pos.x, pos.y, 3.2, 0, Math.PI * 2);
        ctx.fill();
        ctx.shadowBlur = 0;
        ctx.font = "8px Segoe UI, sans-serif";
        ctx.fillStyle = "rgba(" + hotColor + ", 0.8)";
        ctx.fillText(pos.label, pos.x + 6, pos.y - 4);
    }

    window.requestAnimationFrame(draw);
  }

  window.addEventListener("resize", resize);
  window.addEventListener("scroll", function () {
    scrollY = window.scrollY || window.pageYOffset || 0;
  }, { passive: true });
  window.addEventListener("mousemove", function (event) {
    mouse.x = event.clientX;
    mouse.y = event.clientY;
    mouse.active = true;
    spawnCursorToken(performance.now());
  });
  window.addEventListener("mouseleave", function () {
    mouse.active = false;
  });

  scrollY = window.scrollY || 0;
  resize();
  draw();
})();
