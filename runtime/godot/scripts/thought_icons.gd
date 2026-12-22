class_name GeogenThoughtIcons
extends RefCounted
## The pictures in thought balloons and pops (geogen.115.7; hud_thoughts.gd): SVG drawings kept as
## text, on a 64 x 64 sheet, rasterised when first shown. No image files, so a web build has them too.
## The names are npc.py FEELING_ICONS (tests/test_feelings.py compares them).

const SIZE := 128                 ## px a picture is rasterised at
const INK := "stroke='#2b2f3a' stroke-width='3' stroke-linejoin='round' stroke-linecap='round'"
const SVG := {
    # a drumstick
    "food": "<path d='M37 37 L50 50' stroke='#2b2f3a' stroke-width='11' stroke-linecap='round'/><circle cx='54' cy='48' r='5.5' fill='#fff' {ink}/><circle cx='48' cy='54' r='5.5' fill='#fff' {ink}/><path d='M37 37 L50 50' stroke='#fff' stroke-width='6' stroke-linecap='round'/><path d='M9 24 C9 12 20 6 30 9 C42 13 46 26 41 36 C37 43 27 45 20 41 C12 37 9 31 9 24 Z' fill='#c9702f' {ink}/><path d='M17 23 C17 18 21 15 26 15' fill='none' stroke='#f2b27a' stroke-width='4' stroke-linecap='round'/>",
    # a bed, and Zs over it
    "bed": "<path d='M7 24 V54 M57 42 V54' {ink} stroke-width='5'/><rect x='8' y='38' width='49' height='10' rx='3' fill='#5b8def' {ink}/><rect x='11' y='29' width='16' height='9' rx='4' fill='#fff' {ink}/><path d='M34 24 H43 L34 33 H43' fill='none' stroke='#2b2f3a' stroke-width='3.5' stroke-linecap='round' stroke-linejoin='round'/><path d='M46 8 H58 L46 21 H58' fill='none' stroke='#2b2f3a' stroke-width='4' stroke-linecap='round' stroke-linejoin='round'/>",
    # a shower head and drops
    "wash": "<path d='M12 56 V16 C12 8 28 6 30 16' fill='none' stroke='#2b2f3a' stroke-width='5' stroke-linecap='round'/><path d='M18 26 C18 14 44 14 44 26 Z' fill='#b9c3d0' {ink}/><path d='M22 33 V41 M31 33 V43 M40 33 V41 M26 47 V55 M36 48 V56' stroke='#3fa7e0' stroke-width='5' stroke-linecap='round'/>",
    # a magnifying glass
    "look": "<path d='M40 40 L55 55' stroke='#2b2f3a' stroke-width='9' stroke-linecap='round'/><circle cx='26' cy='26' r='17' fill='#cfeaf7' {ink} stroke-width='5'/><path d='M16 24 C17 18 21 15 26 15' fill='none' stroke='#fff' stroke-width='4' stroke-linecap='round'/>",
    # a broom
    "tidy": "<path d='M50 8 L31 34' stroke='#2b2f3a' stroke-width='8' stroke-linecap='round'/><path d='M50 8 L31 34' stroke='#a9713d' stroke-width='4' stroke-linecap='round'/><path d='M22 30 L38 42 C36 50 28 57 20 57 L8 48 C14 45 18 38 22 30 Z' fill='#f0c33c' {ink}/><path d='M24 42 L17 52 M31 45 L25 54' stroke='#2b2f3a' stroke-width='2.5' stroke-linecap='round'/>",
    # two people side by side
    "company": "<circle cx='21' cy='21' r='9' fill='#f0a35e' {ink}/><path d='M6 54 C6 40 12 34 21 34 C30 34 36 40 36 54 Z' fill='#e2574c' {ink}/><circle cx='43' cy='21' r='9' fill='#8a5a3b' {ink}/><path d='M28 54 C28 40 34 34 43 34 C52 34 58 40 58 54 Z' fill='#4c9be2' {ink}/>",
    # a television
    "fun": "<path d='M22 7 L32 18 L42 7' fill='none' {ink} stroke-width='4'/><rect x='7' y='18' width='50' height='35' rx='6' fill='#7a5cc7' {ink}/><rect x='13' y='24' width='30' height='23' rx='4' fill='#d9f3ff' {ink}/><path d='M25 29 L35 35.5 L25 42 Z' fill='#e2574c'/><circle cx='50' cy='29' r='2.5' fill='#fff'/><circle cx='50' cy='38' r='2.5' fill='#fff'/>",
    # a toilet
    "toilet": "<rect x='10' y='8' width='15' height='26' rx='3' fill='#fff' {ink}/><path d='M12 32 H54 C54 44 46 48 38 49 L40 57 H20 L22 47 C16 44 12 39 12 32 Z' fill='#fff' {ink}/><path d='M22 32 H54' stroke='#5b8def' stroke-width='5' stroke-linecap='round'/>",
    "flower": "<path d='M32 34 V58 M32 50 C24 50 20 46 19 41 C27 41 31 45 32 50' fill='#58a846' stroke='#2f7a2c' stroke-width='4' stroke-linecap='round' stroke-linejoin='round'/><g fill='#f06ca0' {ink}><circle cx='32' cy='12' r='8'/><circle cx='43' cy='20' r='8'/><circle cx='39' cy='33' r='8'/><circle cx='25' cy='33' r='8'/><circle cx='21' cy='20' r='8'/></g><circle cx='32' cy='23' r='7' fill='#f6cf45' {ink}/>",
    # a seedling in its earth
    "sprout": "<path d='M8 48 C16 40 48 40 56 48 V56 H8 Z' fill='#8a5a3b' {ink}/><path d='M32 44 V24' stroke='#2f7a2c' stroke-width='5' stroke-linecap='round'/><path d='M32 27 C32 14 22 9 10 10 C10 22 18 29 32 27 Z' fill='#6cc053' {ink}/><path d='M32 22 C33 11 43 5 55 7 C55 19 46 25 32 22 Z' fill='#8bd46a' {ink}/>",
    "book": "<path d='M32 16 C25 9 14 9 6 12 V50 C14 47 25 47 32 54 C39 47 50 47 58 50 V12 C50 9 39 9 32 16 Z' fill='#fff' {ink}/><path d='M32 16 V54' {ink}/><path d='M13 21 C18 19 23 20 27 23 M13 30 C18 28 23 29 27 32 M13 39 C18 37 23 38 27 41 M51 21 C46 19 41 20 37 23 M51 30 C46 28 41 29 37 32 M51 39 C46 37 41 38 37 41' fill='none' stroke='#4c9be2' stroke-width='3' stroke-linecap='round'/>",
    # a steaming pot
    "cook": "<path d='M22 7 C17 12 27 15 22 21 M33 5 C28 10 38 14 33 21 M44 7 C39 12 49 15 44 21' fill='none' stroke='#8b94a5' stroke-width='4' stroke-linecap='round'/><path d='M4 35 H60' stroke='#2b2f3a' stroke-width='6' stroke-linecap='round'/><path d='M12 30 H52 V48 C52 54 48 57 43 57 H21 C16 57 12 54 12 48 Z' fill='#e2574c' {ink}/><path d='M9 29 H55' stroke='#2b2f3a' stroke-width='6' stroke-linecap='round'/>",
    "armchair": "<path d='M15 32 V18 C15 11 20 8 26 8 H38 C44 8 49 11 49 18 V32 Z' fill='#3fa79a' {ink}/><path d='M14 52 V58 M50 52 V58' {ink} stroke-width='5'/><rect x='14' y='34' width='36' height='18' fill='#5cc4b6' {ink}/><rect x='6' y='26' width='11' height='27' rx='5.5' fill='#3fa79a' {ink}/><rect x='47' y='26' width='11' height='27' rx='5.5' fill='#3fa79a' {ink}/>",
    # someone (where no portrait can be taken)
    "person": "<circle cx='32' cy='21' r='13' fill='#f0a35e' {ink}/><path d='M9 58 C9 43 19 38 32 38 C45 38 55 43 55 58 Z' fill='#4c9be2' {ink}/>",
    "heart": "<path d='M32 55 C14 42 7 33 7 22 C7 13 14 8 21 8 C26 8 30 11 32 16 C34 11 38 8 43 8 C50 8 57 13 57 22 C57 33 50 42 32 55 Z' fill='#e8456b' {ink}/><path d='M15 21 C15 17 18 15 21 15' fill='none' stroke='#ffc2d0' stroke-width='4' stroke-linecap='round'/>",
    "heartbreak": "<path d='M32 55 C14 42 7 33 7 22 C7 13 14 8 21 8 C26 8 30 11 32 16 C34 11 38 8 43 8 C50 8 57 13 57 22 C57 33 50 42 32 55 Z' fill='#8b94a5' {ink}/><path d='M32 15 L25 26 L37 32 L28 41 L32 54' fill='none' stroke='#fff' stroke-width='5' stroke-linejoin='round'/><path d='M32 15 L25 26 L37 32 L28 41 L32 54' fill='none' {ink} stroke-width='2.5'/>",
    # a light bulb
    "idea": "<path d='M23 43 C23 36 13 33 13 22 C13 12 21 6 32 6 C43 6 51 12 51 22 C51 33 41 36 41 43 Z' fill='#ffe066' {ink}/><rect x='23' y='43' width='18' height='13' rx='4' fill='#b9c3d0' {ink}/><path d='M24 50 H40' {ink}/>",
}
static var _textures := {}


## The picture called ``icon`` (`idea` for one there is none of).
static func texture(icon: String) -> Texture2D:
    if not SVG.has(icon):
        icon = "idea"
    if not _textures.has(icon):
        var image := Image.new()
        image.load_svg_from_string("<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64' viewBox='0 0 64 64'>%s</svg>"
            % _inked(str(SVG[icon])), SIZE / 64.0)
        image.generate_mipmaps()
        _textures[icon] = ImageTexture.create_from_image(image)
    return _textures[icon]


## ``svg`` with its `{ink}` outlines written in; an element that says its own width keeps that.
static func _inked(svg: String) -> String:
    var out := ""
    for element in svg.split("<", false):
        var ink := INK
        if element.contains("{ink}") and element.contains(" stroke-width="):
            ink = INK.replace(" stroke-width='3'", "")
        out += "<" + element.replace("{ink}", ink)
    return out
