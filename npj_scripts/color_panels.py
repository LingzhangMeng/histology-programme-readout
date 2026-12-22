"""Prof. Meng's R color library, mirrored for Python plotting.

Provenance: /run/media/meng/Documents/Bioinformatics/Color_Panel_2026.08.24.R
Generated mirror; the .R file remains the source of truth.

Usage:
    from color_panels import CP, get, as_cmap
    CP["journals"]["nature"]        # -> ['#E64B35', ...]
    get("china_pair_01")            # -> ['#FFA631', '#003371']
    as_cmap("bioinfo", "featureplot_gradient")
"""

PALETTES = {
    'journals': {
        'jama': ['#BC3C29', '#0072B5', '#E18727', '#20854E', '#7876B1'],
        'science': ['#3B4992', '#EE0000', '#008B45', '#631879', '#008280'],
        'nature': ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F'],
        'green': ['#39A845', '#4ECDC4', '#004225', '#BCB88A', '#4B5320', '#98FB98', '#52B8A8', '#228B22', '#81D8CF', '#50C878'],
    },
    'mixed_01': ['#FBE2A2', '#8C8C94', '#E61A23', '#0A090C', '#F2B6B6', '#664B3A', '#F2B6B6', '#6A90A6', '#B227F4', '#27CFF4', '#FF5A28', '#FFEE28', '#73AE52', '#FBF1D7', '#00CED1', '#FF1493', '#FFB909', '#01795D'],
    'mixed_02': ['#FFFBEA', '#0F64B5', '#08FC2E', '#101820', '#022A99', '#FFFF00', '#FE019A', '#100E0F', '#690DAD', '#34FF1A', '#002169', '#FF043A', '#00D3F6'],
    'mixed_03': ['#C8CAC5', '#11373A', '#7AA534', '#DDDAC4', '#6B04A4', '#2A313D', '#E3BD8D', '#FBC024', '#0F325B', '#E9E6D7', '#2B313F', '#A42423', '#D42E12', '#FF004D', '#FF2400', '#E34234', '#CD0000', '#800020'],
    'dessert_01': ['#F99B51', '#FBCAA3', '#7C9B61', '#CADCCF', '#F2EEE9'],
    'dessert_02': ['#DCE6C8', '#9BB979', '#6E8B59', '#E9E0D0', '#B6C94F'],
    'dessert_03': ['#B23A5D', '#F8C6A0', '#F4E6D2', '#E8A7B5', '#9DAA77'],
    'dessert_04': ['#FAF6F1', '#F2E6D8', '#F6C7CF', '#F7D8CC', '#EADFD6'],
    'dessert_05': ['#FDEEF1', '#F7D9E0', '#D6E9DC', '#FFF9F4', '#C6B7CC'],
    'dessert_06': ['#F7C7D9', '#FDEBDD', '#D9CDE4', '#B9E3DD', '#A6CCE3'],
    'china_pair_01': ['#FFA631', '#003371'],
    'china_pair_02': ['#1BD1A5', '#C83C23'],
    'china_pair_03': ['#7FECAD', '#8C4356'],
    'china_pair_04': ['#E0F0E9', '#F20C00'],
    'china_pair_05': ['#FF8C31', '#50616D'],
    'china_pair_06': ['#25F8CB', '#4C221B'],
    'china_pair_07': ['#FCEFE8', '#BE002F'],
    'china_pair_08': ['#FAFF72', '#3B2E7E'],
    'china_pair_09': ['#126352', '#FD742D'],
    'china_pair_10': ['#023270', '#FD7A99'],
    'china_pair_11': ['#470125', '#FEF2DC'],
    'china_pair_12': ['#FDA503', '#024757'],
    'china_pair_13': ['#FC84AA', '#005CA7'],
    'china_pair_14': ['#A1CD6A', '#1B3A60'],
    'china_pair_15': ['#00489D', '#FED720'],
    'china_pair_16': ['#9834CA', '#101D4B'],
    'bioinfo': {
        'featureplot_gradient': ['#D3D3D3', '#2C7BB6'],
        'combo_1': ['#E7B0C5', '#A1D9DE', '#F3E49C'],
        'combo_2': ['#B63120', '#FB8122', '#E8D174'],
        'combo_3': ['#F83177', '#C6979C', '#FCBED4'],
        'combo_4': ['#8FEDC2', '#FDD741', '#24B4A5'],
        'combo_5': ['#FA2742', '#7384AF', '#F8B79A'],
        'combo_6': ['#F4D474', '#EF5A56', '#F9E9DA'],
        'combo_7': ['#F0E722', '#5381EC', '#C9E2E9'],
        'combo_8': ['#54D5C7', '#EDBA38', '#F65150'],
        'combo_9': ['#67D47E', '#EFEB86', '#F5B11E'],
    },
    'soft_palettes': {
        'morandi_pink': ['#FAF1D6', '#FAD4AE', '#FDAFAB', '#FADEE1', '#D9F1F1', '#B6E3E9'],
        'warm_sunshine': ['#FCEDBE', '#F6CF80', '#EE816A', '#F7C9D3', '#EE84A8', '#D35A7F'],
        'fresh_bright': ['#FDCFBB', '#FF97A5', '#FD8B64', '#FEB78D', '#FFEFB9', '#FCD353'],
        'candy': ['#F886AB', '#FE8D6F', '#FDC453', '#DFDD6C', '#A0DDE0', '#9ADBC5'],
        'dream_blue_pink': ['#F6D7C3', '#ACBFEA', '#C8D5F6', '#FED7DD', '#FFC5CE', '#FFACBB'],
        'pink_blue_gradient': ['#FFD6DA', '#FFC6D0', '#E1F7E7', '#D1EAF5', '#C3D6F2', '#768CCE'],
        'soft_1': ['#AADAF6', '#EDDFED', '#E8EDED'],
    },
    'soft_gradient_01': ['#303241', '#686D4F', '#B7A067', '#C8C2B2', '#4D3930'],
    'soft_gradient_02': ['#2B41A7', '#6283C8', '#CCC776', '#C7AD24', '#1A3431'],
    'soft_gradient_03': ['#F23B3F', '#F2788F', '#F5C2AF', '#F0C333', '#F591EA'],
    'soft_gradient_04': ['#A85835', '#AE8045', '#E9D688', '#F1ECCE', '#9EA3B5'],
    'soft_gradient_05': ['#738D60', '#C8DAAD', '#989E53', '#DEBC31', '#9D471A'],
    'soft_gradient_06': ['#3D578E', '#BFAB68', '#DAD7D0', '#272928', '#BD748F'],
    'soft_gradient_07': ['#5A5F80', '#9BA7B0', '#E0BA7A', '#A7A651', '#FBDC30'],
    'soft_gradient_08': ['#5C351E', '#A57F5B', '#C5B49B', '#413A2C', '#241F1A'],
    'soft_gradient_09': ['#61221A', '#AC2527', '#F8CC5A', '#5C8447', '#2B4868'],
    'soft_gradient_10': ['#EAFFF5', '#FBFF96', '#FAA55A', '#C95D36', '#626CDA'],
    'soft_gradient_11': ['#F9FFE9', '#FBA96D', '#EDE773', '#24C2E5', '#4125A7'],
    'soft_gradient_12': ['#D5306D', '#FF92C1', '#FBE0E0', '#E8B161', '#F0D858'],
    'soft_gradient_13': ['#6EB7D2', '#6DDB9F', '#FDFBF1', '#A172A1', '#E5925E'],
    'soft_gradient_14': ['#F1F1B8', '#E0EBE8', '#F6B9CA', '#3658C9', '#E38A64'],
    'soft_gradient_15': ['#EFEAFC', '#9D96FF', '#FAC75A', '#C936AE', '#BEDA62'],
    'soft_gradient_16': ['#FFFFD2', '#FFEDCA', '#F19502', '#897523', '#250E02'],
    'soft_gradient_17': ['#F2EDEB', '#FDCA51', '#D73345', '#E5A1E5', '#925E78'],
    'soft_gradient_18': ['#F6FFEA', '#FFDE96', '#FAB55A', '#C93638', '#62C4DA'],
    'soft_gradient_19': ['#EAFFF5', '#FBFF96', '#FAA55A', '#C95D36', '#626CDA'],
    'soft_gradient_20': ['#F9FFE9', '#FBA96D', '#EDE773', '#24C2E5', '#4125A7'],
    'soft_gradient_21': ['#D5306D', '#FF92C1', '#FBE0E0', '#E8B161', '#F0D858'],
    'soft_gradient_22': ['#6EB7D2', '#6DDB9F', '#FDFBF1', '#A172A1', '#E5925E'],
    'soft_gradient_23': ['#F1F1B8', '#E0EBE8', '#F6B9CA', '#3658C9', '#E38A64'],
    'soft_gradient_24': ['#EFEAFC', '#9D96FF', '#FAC75A', '#C936AE', '#BEDA62'],
    'soft_gradient_25': ['#FFFFD2', '#FFEDCA', '#F19502', '#897523', '#250E02'],
    'soft_gradient_26': ['#F2EDEB', '#FDCA51', '#D73345', '#E5A1E5', '#925E78'],
    'soft_gradient_27': ['#F6FFEA', '#FFDE96', '#FAB55A', '#C93638', '#62C4DA'],
    'traditional_nature': {
        'qingping': ['#718457', '#8FB794', '#C0D09D', '#E7D69A', '#D5E3D4'],
        'ziai': ['#7C5FA3', '#B785B2', '#8EBFA9', '#DBBFC9', '#C8AE8F'],
        'cuiwei': ['#597789', '#6C94B1', '#94C5D1', '#C0D2DD', '#A0D2E3'],
        'xianghe': ['#DB945A', '#EFB37A', '#E4C2B0', '#EDCF82', '#CFF2F5'],
        'qingmin': ['#528D67', '#ABD4BA', '#C2EDD9', '#51C1C0', '#CFF2F5'],
        'chixiao': ['#EE4866', '#F091A0', '#F0C2A2', '#DD6B4F', '#B47096'],
        'china_pairs': {'mushan': ['#82819E', '#EDEDED'], 'tianshui': ['#73C9D3', '#FDE3DD'], 'lvqing': ['#03A065', '#EBB322'], 'ruozhu': ['#F1653E', '#00A18B'], 'huise': ['#4CAADF', '#EF8E76'], 'yunque': ['#B59A6D', '#A1B5A7']},
        'warm_earth': ['#F4E6C8', '#DCC9A3', '#B99C6D', '#8A624A', '#6F5F4A'],
        'lavender_purple': ['#B8A9C9', '#D8D1E6', '#A9B8C8', '#F7F3ED', '#5D546A'],
        'natural_green': ['#EAF1E3', '#A8B59F', '#8E9678', '#D9C9A3', '#5F6B4F'],
        'soft_pink_rose': ['#F8EFEF', '#CFA6A0', '#A77C74', '#E8D5B7', '#6B544F'],
        'vintage_blue_green': ['#3A506B', '#5BC0BE', '#CDEDF6', '#A8B59F', '#C9A68B'],
    },
    'creative_themes': {
        'ocean_tropical_fish': ['#84B9E5', '#203D8B', '#EE7A00', '#CE4E7E', '#FEE502', '#403634', '#A8A9AB', '#F7F5DE', '#6AC4CF'],
        'tropical_fruit': ['#00B6DE', '#F7B516', '#D01027', '#EA6B1E', '#E84C4D', '#EDDA14', '#C3CA2E', '#73A82D', '#2A6D38'],
        'girl_party': ['#E4007E', '#F8D2E3', '#E9609E', '#920683', '#F3ABAE', '#E61639', '#8EC31E', '#EFEA44', '#92D2DB'],
        'hot_air_balloon': ['#008EB7', '#EA5404', '#EE7700', '#FEDC00', '#51A5DC', '#F5FAFE', '#261F87', '#008554', '#C2E5F9'],
    },
    'creative_themes_v2': {
        'ziyuan_jinhui': ['#7953B1', '#FFC209', '#DEDEDE'],
        'zhihong_fugu': ['#F1E6D8', '#AA2B3A', '#28314E'],
        'qingkong_shenhai': ['#A1FEEF', '#658AE4', '#28314E'],
        'zizong_senlv': ['#FAF3E9', '#A8703F', '#5C614D'],
        'chunlin_molv': ['#D3F2DE', '#99C39E', '#506850'],
        'qingkong_chenguang': ['#1387C0', '#FAEDD1', '#F4520D'],
        'canglan_fenzi': ['#063C85', '#F7C3D9', '#BE5799'],
        'mailang_qingye': ['#F1ECE0', '#117C0D', '#FAC75E'],
        'guzhi_liujin': ['#F0DEBF', '#F6C12C', '#B22A2A'],
    },
    'image_palettes': {
        'business_5': ['#093759', '#F33735', '#AAC2AC', '#EBB690', '#0B4F76'],
        'tulou': ['#F0C238', '#21A79E', '#C3262D', '#1A5853', '#32375F'],
        'brick': ['#D2CAB5', '#AA3724', '#1A5853'],
        'paper_blue': ['#F9F2E0', '#1660AB'],
        'p1': ['#33539E', '#7DACD6'],
        'p2': ['#C0B9DB', '#E9B7D4'],
        'p3': ['#A5678E'],
        'p4': ['#46CACC', '#63BCCE', '#CDB3D8', '#E7B7C7', '#FFBD89'],
        'p5': ['#274C5C', '#47988F'],
        'p6': ['#F9E181', '#FAAC6A', '#D46C51'],
        'p7': ['#85CACF', '#A8DEE0', '#F9E2AE', '#FDC68E', '#A7D676'],
        'classic_blue': ['#17519E', '#F7DD2F', '#4FCBE9'],
        'ocean_teal': ['#1E95D4', '#78CEDE', '#B1E4E7'],
        'teal_harmony': ['#438797', '#58A7B3', '#D1EAF2'],
        'nautical': ['#0176BB', '#C42536', '#DCB582'],
        'soft_purple': ['#8175B6', '#CCC9CE', '#F5C9B3'],
        'pastel_pink': ['#F6AFAD', '#C49EE4', '#E2D8EF'],
        'purple_beige': ['#9799BB', '#E79896', '#D8CCBA'],
        'navy_pink': ['#0C62B7', '#F3B6BB', '#ED7879'],
        'fresh_mint': ['#8FEDC2', '#FDD741', '#24B4A5'],
        'teal_navy': ['#5CE0D8', '#053D61', '#F0C645'],
        'warm_yellow': ['#F4D474', '#EF5A56', '#F9E9DA'],
        'teal_orange': ['#3D8C95', '#DC843F', '#235977'],
        'fresh_green': ['#67D47E', '#EFEB86', '#F5B11E'],
        'soft_lavender': ['#CFC2D9', '#E9A0B2', '#F5D7DF'],
        'bold_orange': ['#F84914', '#59187E', '#2FB4AF'],
        'elegant_purple': ['#847A9F', '#EEB2E3', '#6072A9'],
        'warm_red': ['#B63120', '#FB8122', '#E8D174'],
        'pink_rose': ['#F83177', '#C6979C', '#FCBED4'],
        'pastel_rainbow': ['#E7B0C5', '#A1D9DE', '#F3E49C'],
        'bold_red_blue': ['#FA2742', '#7384AF', '#F8B79A'],
        'bright_yellow': ['#F0E722', '#5381EC', '#C9E2E9'],
        'tropical': ['#54D5C7', '#EDBA38', '#F65150'],
        'ocean_deep': ['#3FD2C7', '#93DCFC', '#074B90'],
        'soft_blue': ['#8E8DE1', '#C3D7F2', '#5B89D8'],
    },
    'unique_color_pool': ['#62102E', '#E0C8D1', '#144A74', '#A27E70', '#BDA3A2', '#ABAB00', '#D12920', '#0B328C', '#EEEAD9', '#8F3430', '#2E201D', '#BEA78B', '#1C2D25', '#EA5532', '#B2A216', '#B9DEC9', '#F2481B', '#1A6840', '#77161B', '#F8C7BE', '#192E77', '#48C0A3', '#1661AB', '#003472', '#813C85', '#FED300', '#EE781F', '#C9AE8C', '#D7C16B', '#6E511E', '#F1939C', '#BCE672', '#F2DE76', '#815C94', '#EEA5D1', '#5CB3CC', '#F0A1A8', '#FEEBC0', '#2874AF', '#F07C82', '#E3B4B8', '#92B3A5', '#C7935F', '#3D6036', '#A64336', '#134857', '#C03851', '#F0C239', '#C08EAF', '#CB3A56', '#EEB8C3', '#BE7E4A', '#F8DF72', '#57C3C2', '#3C3E4B', '#65CBD7', '#C09DBE', '#A72B2B', '#6879A5', '#203D8B', '#EE7A00', '#CE4E7E', '#FEE502', '#403634', '#A8A9AB', '#F7F5DE', '#6AC4CF', '#00B6DE', '#F7B516', '#D01027', '#EA6B1E', '#E84C4D', '#EDDA14', '#C3CA2E', '#73A82D', '#2A6D38', '#E4007E', '#F8D2E3', '#E9609E', '#920683', '#F3ABAE', '#E61639', '#8EC31E', '#EFEA44', '#92D2DB', '#008EB7', '#EA5404', '#EE7700', '#FEDC00', '#51A5DC', '#F5FAFE', '#261F87', '#008554', '#C2E5F9', '#6F5F4A', '#6ECC54', '#8B4513', '#2E8B57', '#FF7F50', '#4169E1', '#DC143C', '#FFD700', '#9370DB', '#20B2AA', '#FF69B4', '#F18F4D', '#0DAFC6', '#47176D', '#EE93A2', '#0F64B5', '#FFB909', '#01795D', '#15336E', '#B22712', '#6ECC54'],
}

CREATIVE_THEMES_V3 = {
    'cangcang_yingcao': ['#F9F0EA', '#ABD4E4', '#6D85C1', '#E0E29D'],
    'chunchen_taoyao': ['#E7E5E3', '#C4D8DF', '#969F6A', '#EAC6B9'],
    'meizi_qingtian': ['#F9F6EC', '#6194BC', '#ADB681', '#E4DFC3'],
    'ruolan_jiangsha': ['#F7EDE5', '#B8DBE6', '#64A2BD', '#E9BAB5'],
    'dongfang_jibai': ['#E5EDF5', '#E6CCB7', '#AAB7CC', '#4F6E9C'],
    'tingwu_jianghong': ['#F8F8F8', '#F6CFDA', '#E2E2AE', '#88B075'],
    'biluo_furong': ['#F7F7EC', '#E6C2D9', '#B3C9E8', '#4A7ABC'],
}

COLOR_PANEL_MIXED = ['#D71A44', '#DB5F51', '#F99A9F', '#DED9B2', '#F2CAC9', '#5D3131', '#EEA2A4', '#5A1216', '#E6DCCCE', '#F17666', '#e07898', '#4D8A6F', '#ABD5B7', '#C9EEDF', '#EADBF6', '#5B4913', '#645822', '#FB9968', '#D2D97A', '#1F2623', '#584717', '#EFEFEF', '#4781C3', '#F8F4E4', '#45C4BE', '#D7ECF1', '#0E80C9', '#106898', '#ECECEB', '#88ABDA', '#EAECF1', '#8BA3C7', '#B2B6B6', '#75C1C4', '#C7D2D4', '#6F94CD', '#35667A', '#7399B5', '#C3AEC4', '#CDE0E7', '#07b0c9', '#956D49', '#E0AE79', '#F8D4E4', '#EBD7C5']


_FLAT = {}


def _index(node, name=None):
    if isinstance(node, dict):
        for key, child in node.items():
            _index(child, key)
    elif name is not None:
        _FLAT[name] = list(node)


_index(PALETTES)
_index(CREATIVE_THEMES_V3)
_FLAT["color_panel"] = list(COLOR_PANEL_MIXED)

# every palette by its own name, regardless of group
CP = _FLAT


def get(name):
    """Return one palette (list of hex strings) by its own name."""
    try:
        return list(_FLAT[name])
    except KeyError:
        raise KeyError(f"unknown palette {name!r}; available: {sorted(_FLAT)[:8]} ...") from None


def as_cmap(cols, n=256, name="cp"):
    """Palette (list of hex) -> matplotlib LinearSegmentedColormap."""
    from matplotlib.colors import LinearSegmentedColormap
    if isinstance(cols, str):
        cols = get(cols)
    return LinearSegmentedColormap.from_list(name, list(cols), N=n)
