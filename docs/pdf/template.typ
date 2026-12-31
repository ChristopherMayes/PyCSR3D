#import "version.typ" as version
#set document(title: "[-doc.title-]", author: ([# for a in doc.authors #]"[-a.name-]",[# endfor #]))
#set page(paper: "us-letter", margin: (x: 1.1in, y: 1in), numbering: "1")
#set text(font: "New Computer Modern", size: 11pt, lang: "en")
#set par(justify: true, leading: 0.62em, spacing: 1.1em)
#set heading(numbering: none)
#show heading: set block(above: 1.6em, below: 0.9em)
#set figure(placement: auto)
#show figure: set block(above: 1.6em, below: 1.6em)
#show figure.caption: it => align(left, text(size: 0.9em, it))
#show raw: set text(size: 0.95em)

// A link to another page of the documentation goes to the website. A label on
// another page is not in this document, so only its text is shown.
#show link: it => {
  if type(it.dest) == str and it.dest.starts-with("/") {
    link("[-options.site-]" + it.dest, it.body)
  } else if type(it.dest) == label and query(it.dest).len() == 0 {
    it.body
  } else {
    text(fill: rgb("#1a4e8a"), it)
  }
}

#align(center)[
  #set par(justify: false)
  #text(size: 17pt, weight: "bold", hyphenate: false)[ [-doc.title-] ]

  #v(0.4em)
  [# for a in doc.authors #][-a.name-][# if not loop.last #], [# endif #][# endfor #]
  #v(0.2em)
  #version.date
  #v(0.2em)
  #text(size: 0.9em)[
    #link("[-options.site-]") \
    Version #link("[-options.repository-]/blob/" + version.commit + "/docs/derivation.md", version.short)
    #if version.changed [with uncommitted changes]
  ]
]
[# if parts.abstract #]
#v(0.8em)
#pad(x: 0.5in)[
  #set text(size: 0.95em)
  #align(center)[*Abstract*]
  [-parts.abstract-]
]
[# endif #]
#v(1em)

[-IMPORTS-]

// Only the equations with a label are numbered, as on the website. The numbers in
// the text come from there.
#set math.equation(numbering: none)
#show math.equation.where(block: true): it => {
  if it.has("label") { math.equation(block: true, numbering: "(1)", it.body) } else { it }
}

[-CONTENT-]

[# if doc.bibtex #]
// Typst reads the article number 014401 as 14401. Those of Physical Review have six digits.
#show bibliography: it => {
  show regex("\\b\\d{5} \\("): m => "0" + m.text
  show "Pycsr3d Version": "PyCSR3D version"   // the style changes the case of a title
  it
}
#bibliography("[-doc.bibtex-]", title: "References", style: "american-physics-society")
[# endif #]
