local title_blocks = 0
local center_next_para = 0

local function latex_escape(text)
  text = text:gsub("\\", "\\textbackslash{}")
  text = text:gsub("([%%$#&_{}])", "\\%1")
  text = text:gsub("%^", "\\textasciicircum{}")
  text = text:gsub("~", "\\textasciitilde{}")
  return text
end

function Header(el)
  if el.level == 1 and title_blocks < 2 then
    title_blocks = title_blocks + 1
    center_next_para = center_next_para + 1
    local text = latex_escape(pandoc.utils.stringify(el.content))
    local size = title_blocks == 1 and "\\LARGE" or "\\Large"
    return pandoc.RawBlock(
      "latex",
      "\\begin{center}" .. size .. "\\bfseries " .. text .. "\\end{center}"
    )
  end
  return el
end

function Para(el)
  if center_next_para > 0 then
    center_next_para = center_next_para - 1
    return {
      pandoc.RawBlock("latex", "\\begin{center}"),
      el,
      pandoc.RawBlock("latex", "\\end{center}")
    }
  end
  return el
end
