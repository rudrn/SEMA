
#let ink = black
#let accent = black
#set page(paper: "a4", fill: white, margin: (x: 22mm, top: 19mm, bottom: 25mm), numbering: "1")
#set text(font: "Libertinus Serif", lang: "en", size: 11pt, fill: ink)
#set par(leading: 0.63em, spacing: 0.85em)
#show heading.where(level: 1): set text(size: 24pt, fill: ink)
#show heading.where(level: 2): set text(size: 15pt, fill: accent)
#show heading.where(level: 2): set block(above: 1.35em, below: 0.65em, sticky: true)
#show heading.where(level: 3): set text(size: 12pt, fill: accent)
#show heading.where(level: 3): set block(above: 1.05em, below: 0.5em, sticky: true)
#show quote: set text(fill: accent)
#set table(stroke: (bottom: 0.4pt + gray), inset: (x: 7pt, y: 5pt))
#set table.cell(breakable: false)
#show table.header: set text(weight: "bold")

// Keep grouped factors, fractions, powers, and function arguments together.
#let math-parts(body) = {
  let parts = ()
  let term = []
  let has-operand = false
  let operator = false
  for item in body.fields().at("children", default: (body,)) {
    let value = item.fields().at("text", default: "")
    if value in ("+", "−", "=", "≠", "≤", "≥", "<", ">") and has-operand and not operator {
      parts.push(term)
      term = []
    }
    term += item
    if item.func() != [ ].func() {
      operator = value in ("+", "−", "=", "≠", "≤", "≥", "<", ">")
      has-operand = true
    }
  }
  parts.push(term)
  parts
}

#let math-line(body) = box(math.equation(block: false, math.display(body)))

#let wrap-math(body, width) = {
  let indent = calc.min(text.size, width / 10)
  let lines = ()
  let line = []
  for part in math-parts(body) {
    let available = if lines.len() == 0 { width } else { width - indent }
    if line != [] and measure(math-line(line + part)).width > available {
      lines.push(line)
      line = []
    }
    line += part
  }
  lines.push(line)
  let rows = lines.enumerate().map(((index, line)) => {
    let inset = if index == 0 { 0pt } else { indent }
    let available = width - inset
    let formula = math-line(line)
    let natural = measure(formula).width
    if natural > available {
      formula = text(size: text.size * (available.to-absolute() / natural.to-absolute()), formula)
    }
    pad(left: inset, formula)
  })
  stack(spacing: 0.75em, ..rows)
}

#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): it => layout(size => {
  let number = counter(math.equation).display("(1)")
  let gap = measure(number).width + 8pt
  if measure(math-line(it.body)).width <= size.width - 2 * gap {
    it
  } else {
    grid(
      columns: (1fr, auto),
      column-gutter: 8pt,
      wrap-math(it.body, size.width - gap),
      align(horizon, number),
    )
  }
})

// Formula-only cells may be narrower than a page. Preserve normal table sizing
// and use the cell's allocated width when its contents are laid out.
#show table.cell: it => {
  let body = it.body
  if body.func() == math.equation and not body.block {
    layout(size => {
      if measure(body).width <= size.width {
        body
      } else {
        wrap-math(body.body, size.width)
      }
    })
  } else {
    it
  }
}
