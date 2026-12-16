# SPDX-License-Identifier: Apache-2.0
"""Render the ObsSplat README and documentation banner art in both themes.

Run `make -C docs install` for the pinned Geist fonts, then run this script
with fonttools[woff] installed. SVG text is outlined for external image hosts.
"""

from __future__ import annotations

import argparse
import math
import os
from itertools import groupby
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

REPO_ROOT = Path(__file__).resolve().parents[1]


THEMES = {
    "light": dict(
        bg="#ffffff",
        paper="#f2f6ff",
        fg="#101113",
        dim="#454b57",
        blue="#254add",
        sky="#709aff",
        border="#d1d9e0",
    ),
    "dark": dict(
        bg="#0b0c0f",
        paper="#10162c",
        fg="#f7f8fa",
        dim="#bcc3d1",
        blue="#90afff",
        sky="#486aff",
        border="#3d444d",
    ),
}


# LatrixLabs wordmark vector paths (1044x200 viewBox).
WORDMARK_PATHS: list[tuple[str, bool]] = [
    (
        "M190.885 0C195.653 0 199.522 3.87698 199.522 8.65784V191.342C199.522 196.122 195.653 200 190.885 200H8.63713C3.86771 200 0 196.122 0 191.342V8.65784C2.01869e-06 3.87698 3.86771 1.01684e-08 8.63713 0H190.885ZM32.323 33.3313C31.3697 33.3315 30.5973 34.109 30.5968 35.0647V165.887C30.597 166.843 31.3696 167.618 32.323 167.618H78.0599C79.0137 167.618 79.789 166.843 79.7892 165.887V149.35C79.7891 148.394 79.0138 147.62 78.0599 147.62H52.2764C51.3228 147.619 50.5473 146.842 50.5472 145.886V55.0659C50.5472 54.1099 51.3227 53.3327 52.2764 53.3325H78.0599C79.0135 53.3323 79.7888 52.558 79.7892 51.6022V35.0647C79.7888 34.1088 79.0135 33.3315 78.0599 33.3313H32.323ZM122.798 33.3313C121.845 33.3313 121.069 34.1088 121.069 35.0647V51.6022C121.069 52.558 121.845 53.3325 122.798 53.3325H148.582C149.536 53.3327 150.308 54.1098 150.308 55.0659V145.886C150.308 146.842 149.535 147.619 148.582 147.62H122.798C121.844 147.62 121.069 148.394 121.069 149.35V165.887C121.069 166.843 121.844 167.618 122.798 167.618H168.535C169.489 167.617 170.261 166.843 170.261 165.887V35.0647C170.261 34.1091 169.488 33.3318 168.535 33.3313H122.798Z",
        True,
    ),
    (
        "M359.843 70.9259C371.813 70.926 380.792 73.7745 386.777 79.4739C392.863 85.1739 395.905 93.5258 395.905 104.526V131.976C395.905 134.276 396.257 135.824 396.955 136.624C397.753 137.324 398.899 137.674 400.395 137.674H402.639V153.125C401.941 153.325 400.794 153.526 399.199 153.726C397.702 153.926 396.205 154.025 394.708 154.025C391.516 154.025 388.523 153.474 385.73 152.374C383.037 151.274 380.841 149.426 379.145 146.826C378.143 145.232 377.442 143.252 377.032 140.891C376.041 142.888 374.752 144.717 373.159 146.375C370.665 149.074 367.373 151.176 363.283 152.676C359.293 154.176 354.654 154.926 349.367 154.926C341.088 154.925 334.305 153.024 329.018 149.225C323.831 145.325 321.236 139.926 321.236 133.026C321.236 125.926 323.429 120.475 327.818 116.675C332.307 112.775 338.892 109.924 347.571 108.124L373.461 103.024C373.461 97.8246 372.262 93.9237 369.868 91.3239C367.574 88.6244 364.232 87.2743 359.843 87.2742C355.554 87.2742 352.212 88.2747 349.818 90.274C347.423 92.1741 345.876 95.0251 345.178 98.8251L322.582 97.7753C324.078 88.9755 328.019 82.3259 334.403 77.8259C340.888 73.2259 349.368 70.9259 359.843 70.9259ZM355.203 121.024C351.612 121.723 348.869 122.925 346.974 124.625C345.178 126.225 344.28 128.327 344.28 130.927C344.28 133.626 345.179 135.726 346.974 137.225C348.77 138.725 351.364 139.474 354.756 139.474C358.446 139.474 361.69 138.775 364.483 137.375C367.275 135.875 369.469 133.725 371.065 130.927C372.661 128.127 373.461 124.824 373.461 121.024V117.126L355.203 121.024Z",
        True,
    ),
    (
        "M791.669 70.9259C803.64 70.926 812.618 73.7745 818.603 79.4739C824.689 85.1739 827.731 93.5258 827.731 104.526V131.976C827.731 134.276 828.083 135.824 828.781 136.624C829.579 137.324 830.725 137.674 832.221 137.674H834.465V153.125C833.767 153.325 832.62 153.526 831.025 153.726C829.528 153.926 828.031 154.025 826.534 154.025C823.342 154.025 820.349 153.474 817.556 152.374C814.863 151.274 812.667 149.426 810.971 146.826C809.969 145.232 809.268 143.252 808.858 140.891C807.867 142.888 806.578 144.717 804.986 146.375C802.492 149.074 799.199 151.176 795.109 152.676C791.119 154.176 786.48 154.926 781.193 154.926C772.914 154.925 766.131 153.024 760.844 149.225C755.657 145.325 753.063 139.926 753.062 133.026C753.062 125.926 755.255 120.475 759.644 116.675C764.133 112.775 770.718 109.924 779.397 108.124L805.287 103.024C805.287 97.8246 804.089 93.9237 801.694 91.3239C799.4 88.6244 796.058 87.2743 791.669 87.2742C787.38 87.2742 784.038 88.2747 781.644 90.274C779.249 92.1741 777.702 95.0251 777.004 98.8251L754.408 97.7753C755.904 88.9755 759.845 82.3259 766.23 77.8259C772.714 73.2259 781.194 70.9259 791.669 70.9259ZM787.029 121.024C783.438 121.723 780.696 122.925 778.8 124.625C777.004 126.225 776.106 128.327 776.106 130.927C776.106 133.626 777.005 135.726 778.8 137.225C780.596 138.725 783.19 139.474 786.582 139.474C790.273 139.474 793.516 138.775 796.309 137.375C799.101 135.875 801.295 133.725 802.891 130.927C804.487 128.127 805.287 124.824 805.287 121.024V117.126L787.029 121.024Z",
        True,
    ),
    (
        "M867.528 84.1248C869.623 80.4252 872.715 77.3258 876.804 74.826C880.895 72.226 885.684 70.9259 891.171 70.9259C897.955 70.926 903.841 72.675 908.829 76.1749C913.817 79.5749 917.656 84.4259 920.349 90.7257C923.142 97.0255 924.541 104.425 924.541 112.924C924.541 121.424 923.143 128.826 920.349 135.126C917.656 141.425 913.817 146.326 908.829 149.826C903.841 153.226 897.955 154.925 891.171 154.926C885.585 154.926 880.696 153.724 876.506 151.324C872.416 148.924 869.223 145.575 866.928 141.275L866.481 153.125H845.081V46.6248H867.528V84.1248ZM885.037 88.1744C881.346 88.1744 878.152 89.1746 875.459 91.1743C872.865 93.0743 870.87 95.8758 869.473 99.5758C868.177 103.276 867.528 107.725 867.528 112.924C867.528 118.024 868.176 122.426 869.473 126.126C870.87 129.825 872.865 132.674 875.459 134.674C878.152 136.674 881.294 137.674 884.884 137.674C889.872 137.674 893.865 135.526 896.858 131.226C899.951 126.826 901.495 120.724 901.495 112.924C901.495 105.125 900 99.0752 897.007 94.7754C894.015 90.3757 890.024 88.1748 885.037 88.1744Z",
        True,
    ),
    (
        "M971.682 70.9259C979.263 70.926 985.598 72.1242 990.685 74.5239C995.872 76.9237 999.863 80.2244 1002.66 84.4238C1005.55 88.5238 1007.35 93.226 1008.04 98.526L985.449 99.4263C985.15 96.8263 984.35 94.6253 983.053 92.8253C981.856 90.9255 980.311 89.4735 978.416 88.4735C976.521 87.3737 974.226 86.8257 971.533 86.8256C967.542 86.8256 964.448 87.6739 962.253 89.3738C960.158 90.9738 959.111 93.1252 959.111 95.8252C959.111 97.8249 959.559 99.4753 960.457 100.775C961.454 101.975 963.051 102.975 965.246 103.775C967.441 104.575 970.384 105.225 974.075 105.725C982.654 106.925 989.439 108.625 994.427 110.825C999.515 112.924 1003.16 115.575 1005.35 118.774C1007.55 121.974 1008.64 125.925 1008.64 130.624C1008.64 135.824 1007.15 140.226 1004.15 143.826C1001.16 147.426 996.97 150.175 991.584 152.075C986.296 153.975 980.011 154.925 972.729 154.926C964.449 154.926 957.516 153.774 951.929 151.474C946.343 149.074 942.053 145.876 939.06 141.876C936.167 137.776 934.521 133.074 934.122 127.774L956.868 127.026C957.566 130.826 959.163 133.777 961.656 135.876C964.15 137.976 967.842 139.026 972.729 139.026C976.719 139.026 979.811 138.375 982.006 137.076C984.3 135.776 985.449 133.776 985.449 131.076C985.449 129.376 985.051 127.974 984.252 126.874C983.454 125.674 981.857 124.674 979.464 123.874C977.169 122.974 973.726 122.175 969.137 121.475C960.658 119.975 954.023 118.226 949.235 116.226C944.447 114.226 941.056 111.625 939.06 108.426C937.065 105.226 936.068 101.325 936.068 96.7255C936.068 89.0255 939.011 82.825 944.897 78.125C950.882 73.3254 959.811 70.9259 971.682 70.9259Z",
        False,
    ),
    ("M261.397 133.926H310.331V153.125H238.652V46.6248H261.397V133.926Z", False),
    (
        "M441.614 72.7264H462.715V89.5264H441.614V126.276C441.614 130.175 442.414 132.826 444.01 134.225C445.706 135.625 448.199 136.325 451.49 136.325H462.715V153.125H443.261C434.981 153.125 428.894 151.224 425.004 147.424C421.114 143.525 419.167 137.375 419.167 128.976V89.5264H406.298V72.7264H419.167V53.8239H441.614V72.7264Z",
        False,
    ),
    (
        "M499.179 89.0625C500.507 84.3036 502.328 80.6573 504.644 78.125C507.936 74.5253 512.476 72.7264 518.261 72.7264H525.592V91.3239H518.261C514.071 91.3239 510.628 91.8749 507.935 92.9749C505.241 94.0747 503.197 95.8245 501.8 98.2239C500.503 100.624 499.855 103.875 499.855 107.974V153.125H477.408V72.7264H498.658L499.179 89.0625Z",
        False,
    ),
    ("M559.77 153.125H537.323V72.7264H559.77V153.125Z", False),
    (
        "M610.712 98.526L627.323 72.7264H651.715L624.032 112.476L652.464 153.125H628.672L611.014 125.824L593.207 153.125H568.964L597.545 112.326L569.713 72.7264H593.505L610.712 98.526Z",
        False,
    ),
    ("M693.223 133.926H742.157V153.125H670.478V46.6248H693.223V133.926Z", False),
    ("M1044 153.125H1019.61V130.176H1044V153.125Z", False),
    ("M560.068 62.8235H536.875V44.8242H560.068V62.8235Z", False),
]

# Lucide icons (ISC license) for the README action buttons.
LUCIDE_BUTTONS: dict[str, tuple[str, str, bool]] = {
    "documentation": (
        "Documentation",
        "M12 7v14M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z",
        True,
    ),
    "quick-start": ("Quick Start", "M4 17l6-6-6-6M12 19h8", False),
    "results": ("Results", "M12 14l4-4M3.34 19a10 10 0 1 1 17.32 0", False),
    "changelog": (
        "Changelog",
        "M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8M3 3v5h5M12 7v5l4 2",
        False,
    ),
}

# Official Hugging Face mark (95x88) paths for the README action button.
HF_LOGO_PATHS: list[tuple[str, str, bool]] = [
    ("#FFD21E", "M47.21 76.5a34.75 34.75 0 1 0 0-69.5 34.75 34.75 0 0 0 0 69.5Z", False),
    (
        "#FF9D0B",
        "M81.96 41.75a34.75 34.75 0 1 0-69.5 0 34.75 34.75 0 0 0 69.5 0Zm-73.5 0a38.75 38.75 0 1 1 77.5 0 38.75 38.75 0 0 1-77.5 0Z",
        False,
    ),
    (
        "#3A3B45",
        "M58.5 32.3c1.28.44 1.78 3.06 3.07 2.38a5 5 0 1 0-6.76-2.07c.61 1.15 2.55-.72 3.7-.32ZM34.95 32.3c-1.28.44-1.79 3.06-3.07 2.38a5 5 0 1 1 6.76-2.07c-.61 1.15-2.56-.72-3.7-.32Z",
        False,
    ),
    (
        "#FF323D",
        "M46.96 56.29c9.83 0 13-8.76 13-13.26 0-2.34-1.57-1.6-4.09-.36-2.33 1.15-5.46 2.74-8.9 2.74-7.19 0-13-6.88-13-2.38s3.16 13.26 13 13.26Z",
        False,
    ),
    (
        "#3A3B45",
        "M39.43 54a8.7 8.7 0 0 1 5.3-4.49c.4-.12.81.57 1.24 1.28.4.68.82 1.37 1.24 1.37.45 0 .9-.68 1.33-1.35.45-.7.89-1.38 1.32-1.25a8.61 8.61 0 0 1 5 4.17c3.73-2.94 5.1-7.74 5.1-10.7 0-2.34-1.57-1.6-4.09-.36l-.14.07c-2.31 1.15-5.39 2.67-8.77 2.67s-6.45-1.52-8.77-2.67c-2.6-1.29-4.23-2.1-4.23.29 0 3.05 1.46 8.06 5.47 10.97Z",
        True,
    ),
    (
        "#FF9D0B",
        "M70.71 37a3.25 3.25 0 1 0 0-6.5 3.25 3.25 0 0 0 0 6.5ZM24.21 37a3.25 3.25 0 1 0 0-6.5 3.25 3.25 0 0 0 0 6.5ZM17.52 48c-1.62 0-3.06.66-4.07 1.87a5.97 5.97 0 0 0-1.33 3.76 7.1 7.1 0 0 0-1.94-.3c-1.55 0-2.95.59-3.94 1.66a5.8 5.8 0 0 0-.8 7 5.3 5.3 0 0 0-1.79 2.82c-.24.9-.48 2.8.8 4.74a5.22 5.22 0 0 0-.37 5.02c1.02 2.32 3.57 4.14 8.52 6.1 3.07 1.22 5.89 2 5.91 2.01a44.33 44.33 0 0 0 10.93 1.6c5.86 0 10.05-1.8 12.46-5.34 3.88-5.69 3.33-10.9-1.7-15.92-2.77-2.78-4.62-6.87-5-7.77-.78-2.66-2.84-5.62-6.25-5.62a5.7 5.7 0 0 0-4.6 2.46c-1-1.26-1.98-2.25-2.86-2.82A7.4 7.4 0 0 0 17.52 48Zm0 4c.51 0 1.14.22 1.82.65 2.14 1.36 6.25 8.43 7.76 11.18.5.92 1.37 1.31 2.14 1.31 1.55 0 2.75-1.53.15-3.48-3.92-2.93-2.55-7.72-.68-8.01.08-.02.17-.02.24-.02 1.7 0 2.45 2.93 2.45 2.93s2.2 5.52 5.98 9.3c3.77 3.77 3.97 6.8 1.22 10.83-1.88 2.75-5.47 3.58-9.16 3.58-3.81 0-7.73-.9-9.92-1.46-.11-.03-13.45-3.8-11.76-7 .28-.54.75-.76 1.34-.76 2.38 0 6.7 3.54 8.57 3.54.41 0 .7-.17.83-.6.79-2.85-12.06-4.05-10.98-8.17.2-.73.71-1.02 1.44-1.02 3.14 0 10.2 5.53 11.68 5.53.11 0 .2-.03.24-.1.74-1.2.33-2.04-4.9-5.2-5.21-3.16-8.88-5.06-6.8-7.33.24-.26.58-.38 1-.38 3.17 0 10.66 6.82 10.66 6.82s2.02 2.1 3.25 2.1c.28 0 .52-.1.68-.38.86-1.46-8.06-8.22-8.56-11.01-.34-1.9.24-2.85 1.31-2.85Z",
        False,
    ),
    (
        "#FFD21E",
        "M38.6 76.69c2.75-4.04 2.55-7.07-1.22-10.84-3.78-3.77-5.98-9.3-5.98-9.3s-.82-3.2-2.69-2.9c-1.87.3-3.24 5.08.68 8.01 3.91 2.93-.78 4.92-2.29 2.17-1.5-2.75-5.62-9.82-7.76-11.18-2.13-1.35-3.63-.6-3.13 2.2.5 2.79 9.43 9.55 8.56 11-.87 1.47-3.93-1.71-3.93-1.71s-9.57-8.71-11.66-6.44c-2.08 2.27 1.59 4.17 6.8 7.33 5.23 3.16 5.64 4 4.9 5.2-.75 1.2-12.28-8.53-13.36-4.4-1.08 4.11 11.77 5.3 10.98 8.15-.8 2.85-9.06-5.38-10.74-2.18-1.7 3.21 11.65 6.98 11.76 7.01 4.3 1.12 15.25 3.49 19.08-2.12Z",
        False,
    ),
    (
        "#FF9D0B",
        "M77.4 48c1.62 0 3.07.66 4.07 1.87a5.97 5.97 0 0 1 1.33 3.76 7.1 7.1 0 0 1 1.95-.3c1.55 0 2.95.59 3.94 1.66a5.8 5.8 0 0 1 .8 7 5.3 5.3 0 0 1 1.78 2.82c.24.9.48 2.8-.8 4.74a5.22 5.22 0 0 1 .37 5.02c-1.02 2.32-3.57 4.14-8.51 6.1-3.08 1.22-5.9 2-5.92 2.01a44.33 44.33 0 0 1-10.93 1.6c-5.86 0-10.05-1.8-12.46-5.34-3.88-5.69-3.33-10.9 1.7-15.92 2.78-2.78 4.63-6.87 5.01-7.77.78-2.66 2.83-5.62 6.24-5.62a5.7 5.7 0 0 1 4.6 2.46c1-1.26 1.98-2.25 2.87-2.82A7.4 7.4 0 0 1 77.4 48Zm0 4c-.51 0-1.13.22-1.82.65-2.13 1.36-6.25 8.43-7.76 11.18a2.43 2.43 0 0 1-2.14 1.31c-1.54 0-2.75-1.53-.14-3.48 3.91-2.93 2.54-7.72.67-8.01a1.54 1.54 0 0 0-.24-.02c-1.7 0-2.45 2.93-2.45 2.93s-2.2 5.52-5.97 9.3c-3.78 3.77-3.98 6.8-1.22 10.83 1.87 2.75 5.47 3.58 9.15 3.58 3.82 0 7.73-.9 9.93-1.46.1-.03 13.45-3.8 11.76-7-.29-.54-.75-.76-1.34-.76-2.38 0-6.71 3.54-8.57 3.54-.42 0-.71-.17-.83-.6-.8-2.85 12.05-4.05 10.97-8.17-.19-.73-.7-1.02-1.44-1.02-3.14 0-10.2 5.53-11.68 5.53-.1 0-.19-.03-.23-.1-.74-1.2-.34-2.04 4.88-5.2 5.23-3.16 8.9-5.06 6.8-7.33-.23-.26-.57-.38-.98-.38-3.18 0-10.67 6.82-10.67 6.82s-2.02 2.1-3.24 2.1a.74.74 0 0 1-.68-.38c-.87-1.46 8.05-8.22 8.55-11.01.34-1.9-.24-2.85-1.31-2.85Z",
        False,
    ),
    (
        "#FFD21E",
        "M56.33 76.69c-2.75-4.04-2.56-7.07 1.22-10.84 3.77-3.77 5.97-9.3 5.97-9.3s.82-3.2 2.7-2.9c1.86.3 3.23 5.08-.68 8.01-3.92 2.93.78 4.92 2.28 2.17 1.51-2.75 5.63-9.82 7.76-11.18 2.13-1.35 3.64-.6 3.13 2.2-.5 2.79-9.42 9.55-8.55 11 .86 1.47 3.92-1.71 3.92-1.71s9.58-8.71 11.66-6.44c2.08 2.27-1.58 4.17-6.8 7.33-5.23 3.16-5.63 4-4.9 5.2.75 1.2 12.28-8.53 13.36-4.4 1.08 4.11-11.76 5.3-10.97 8.15.8 2.85 9.05-5.38 10.74-2.18 1.69 3.21-11.65 6.98-11.76 7.01-4.31 1.12-15.26 3.49-19.08-2.12Z",
        False,
    ),
]

# Verified 64-window x4 degradation board (Adobe240 valid, PSNR-Y Average, dB).
DEGRADATION_BOARD: list[tuple[str, float, float]] = [
    ("clean", 32.56, 32.72),
    ("exp3", 32.49, 30.43),
    ("exp7", 31.44, 27.80),
    ("noise", 28.62, 25.97),
    ("H.264", 26.93, 25.81),
    ("H.265", 26.50, 25.55),
    ("security", 26.83, 24.96),
    ("night", 25.84, 23.63),
]

# Verified end-to-end uint8 -> uint8 throughput for README (GH200 Hopper vs RTX 5090 Blackwell).
# Full 5-GPU + CPU tables live in the documentation.
WORKLOAD_THROUGHPUT: list[tuple[str, str, float, float]] = [
    ("×4, 8×t", "720p output", 355.9, 230.2),
    ("×8, 2×t", "1080p output", 215.3, 172.0),
    ("×4, 1×t", "720p output", 61.5, 50.5),
]
TILED_1440P: tuple[float, float] = (5.19, 3.86)

# Exact 4x4 ordered Bayer threshold matrix used by LatrixLabs Shade (levels 1..3 -> 4/16, 8/16, 12/16).
BAYER_4X4: tuple[int, ...] = (0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5)


class Outliner:
    """Convert Geist Sans and Geist Mono labels to portable SVG paths."""

    def __init__(self, sans: Path, mono: Path) -> None:
        self.files = {"sans": sans, "mono": mono}
        self.cache: dict[tuple[str, int], tuple] = {}

    def _font(self, family: str, weight: int):
        key = (family, weight)
        if key not in self.cache:
            font = TTFont(str(self.files[family]))
            if "fvar" in font:
                font = instantiateVariableFont(font, {"wght": weight})
            self.cache[key] = (
                font.getGlyphSet(),
                font.getBestCmap(),
                font["hmtx"],
                font["head"].unitsPerEm,
            )
        return self.cache[key]

    def width(
        self, text: str, size: float, family: str = "sans", weight: int = 400, tracking: float = 0.0
    ) -> float:
        _, cmap, hmtx, upm = self._font(family, weight)
        total = sum(hmtx[cmap[ord(c)]][0] for c in text) * size / upm
        return total + tracking * size * max(0, len(text) - 1)

    def path(
        self,
        text: str,
        x: float,
        y: float,
        size: float,
        *,
        family: str = "sans",
        weight: int = 400,
        tracking: float = 0.0,
        fill: str,
        opacity: float = 1.0,
        anchor: str = "start",
    ) -> str:
        glyphs, cmap, hmtx, upm = self._font(family, weight)
        scale = size / upm
        if anchor != "start":
            w = self.width(text, size, family, weight, tracking)
            x -= w if anchor == "end" else w / 2.0
        parts: list[str] = []
        for c in text:
            name = cmap[ord(c)]
            pen = SVGPathPen(glyphs, ntos=lambda v: f"{v:.2f}".rstrip("0").rstrip("."))
            glyphs[name].draw(TransformPen(pen, (scale, 0, 0, -scale, x, y)))
            if pen.getCommands():
                parts.append(pen.getCommands())
            x += hmtx[name][0] * scale + tracking * size
        op = f' fill-opacity="{opacity:g}"' if opacity < 1.0 else ""
        return f'<path d="{"".join(parts)}" fill="{fill}"{op}/>'


def _wordmark(fill: str, x: float, y: float, scale: float) -> str:
    even_odd = ' fill-rule="evenodd" clip-rule="evenodd"'
    body = "".join(f'<path{even_odd if eo else ""} d="{d}"/>' for d, eo in WORDMARK_PATHS)
    return f'<g transform="translate({x:g} {y:g}) scale({scale:.4f})" fill="{fill}">{body}</g>'


def _shades(color: str, cell: int = 2, prefix: str = "s") -> str:
    """The four LatrixLabs shade levels, on a screen-aligned Bayer grid."""
    definitions = []
    for level in (1, 2, 3):
        pixels = "".join(
            f"M{i % 4} {i // 4}h1v1h-1Z" for i, value in enumerate(BAYER_4X4) if value < level * 4
        )
        definitions.append(
            f'<pattern id="{prefix}{level}" width="{4 * cell}" height="{4 * cell}" patternUnits="userSpaceOnUse">'
            f'<path transform="scale({cell})" d="{pixels}" fill="{color}"/></pattern>'
        )
    return "".join(definitions)


def _scene(step: int, instant: int) -> str:
    """Sample a moving sun, layered ridges and lake at the resolution of this video frame."""
    paths: list[list[str]] = [[], [], [], []]
    sun = 207 + 11 * instant
    for y in range(0, 208, step):
        row = []
        for x in range(0, 352, step):
            u, v = x + step / 2, y + step / 2
            # Parallax: the nearer the ridge, the farther it moves between observations.
            shade = 0
            if v < 148:
                for layer, (peak, height) in enumerate([(167, 61), (61, 78), (314, 54), (6, 103)], 1):
                    p = u + instant * layer * 4
                    ridge = height + abs(p - peak) * 0.44
                    ridge += 7 * math.sin(p / 17 + layer) + 4 * math.sin(p / 7) + 2 * math.sin(p / 2.6)
                    if v >= ridge:
                        shade = layer
                if not shade and math.hypot(u - sun, v - 43) < 28:
                    shade = 4
            else:
                # Horizontal glints converge beneath the sun.
                ripple = math.sin(v * 1.74 + instant) + math.sin(u * 0.09 + v * 0.7)
                shade = 1 if ripple < 0.35 else 2
                if abs(u - sun + 13 * ripple) < (v - 140) * 0.42:
                    shade = 0
                if v < 152 or v > 165 + 0.19 * min(u, 352 - u) + 6 * ripple:
                    shade = 4 if ripple < 0.4 else 3
            row.append(shade)
        start = 0
        for level, group in groupby(row):
            length = len(list(group)) * step
            if level:
                paths[level - 1].append(f"M{start} {y}h{length}v{step}h-{length}Z")
            start += length
    return "".join(
        f'<path d="{"".join(commands)}" fill="{fill}"/>'
        for commands, fill in zip(paths, ["url(#s1)", "url(#s2)", "url(#s3)", "white"], strict=True)
    )


def _art(t: dict[str, str]) -> str:
    """Shared 680 × 420 illustration for the README and the documentation hero."""
    blue = t["blue"]
    defs = [
        _shades("white", 3),
        '<pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse">'
        f'<path d="M10 10h2v2h-2Z" fill="{blue}"/></pattern>',
        '<radialGradient id="falloff"><stop stop-color="white"/>'
        '<stop offset="1" stop-color="white" stop-opacity="0"/></radialGradient>',
        '<mask id="field"><ellipse cx="345" cy="210" rx="350" ry="280" fill="url(#falloff)"/></mask>',
        f'<linearGradient id="ink" x2="0.9" y2="0.5"><stop stop-color="{t["sky"]}"/>'
        f'<stop offset="1" stop-color="{blue}"/></linearGradient>',
    ]
    layers = ['<rect width="680" height="420" fill="url(#dots)" opacity=".35" mask="url(#field)"/>']
    # Two coarse observations behind the finer reconstruction at the intermediate instant.
    for i, (instant, opacity) in enumerate([(-1, 0.27), (1, 0.52), (0, 1)]):
        x, y = 62 + 102 * i, 108 + 34 * i
        transform = f"matrix(1 -.22 0 1 {x} {y})"
        defs.append(
            f'<mask id="frame{i}" maskUnits="userSpaceOnUse" x="0" y="0" width="680" height="420">'
            f'<g transform="{transform}">{_scene(4 if instant == 0 else 16, instant)}</g></mask>'
        )
        layers.append(
            f'<rect transform="{transform}" width="352" height="208" fill="{t["paper"]}" '
            f'stroke="{blue}" stroke-opacity="{opacity}" stroke-width="1.5"/>'
            f'<rect x="{x}" y="{y - 78}" width="352" height="286" opacity="{opacity}" '
            f'fill="url(#ink)" mask="url(#frame{i})"/>'
        )
    # Focus brackets on the reconstructed frame.
    layers.append(
        f'<path transform="{transform}" d="M-8 18V-8H20 M332 -8H360V18 M360 190V216H332 M20 216H-8V190" '
        f'fill="none" stroke="{blue}" stroke-width="5"/>'
    )
    return "<defs>" + "".join(defs) + "</defs>\n" + "\n".join(layers)


def _svg(width: int, height: int, label: str, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" fill="none" role="img" aria-label="{label}">\n'
        f"<title>{label}</title>\n{body}\n</svg>\n"
    )


def _frame(width: int, height: int, t: dict[str, str]) -> str:
    """GitHub's 1px border and 6px outer radius, even when the README scales the SVG."""
    # Convert CSS pixels to viewBox units. Static renderers use the native-size attributes.
    return (
        "<style>@supports (width:calc(1px * (1px / 1px))){.frame{"
        f"--px:calc({width}px / (100vw / 1px));"
        "x:calc(.5 * var(--px));y:calc(.5 * var(--px));"
        "width:calc(100% - var(--px));height:calc(100% - var(--px));"
        "rx:calc(5.5 * var(--px));ry:calc(5.5 * var(--px))}}</style>"
        f'<rect class="frame" x=".5" y=".5" width="{width - 1}" height="{height - 1}" rx="5.5" '
        f'fill="{t["bg"]}" stroke="{t["border"]}" stroke-width="1" vector-effect="non-scaling-stroke"/>'
    )


def render_banner(g: Outliner, t: dict[str, str], art: str) -> str:
    blue = t["blue"]
    body = [
        _frame(1280, 420, t),
        f'<g transform="translate(600 0)">{art}</g>',
        _wordmark(t["fg"], 64, 52, 0.17),
        g.path("ObsSplat", 58, 214, 102, weight=540, tracking=-0.065, fill=t["fg"]),
        g.path("Continuous space-time video super-resolution", 64, 278, 25, tracking=-0.023, fill=t["dim"]),
        g.path("for real-world footage.", 64, 312, 25, tracking=-0.023, fill=t["dim"]),
        f"<defs>{_shades(blue, prefix='key')}</defs>",
        *[
            f'<rect x="{64 + 21 * i}" y="354" width="16" height="16" fill="{fill}"/>'
            for i, fill in enumerate(["url(#key1)", "url(#key2)", "url(#key3)", blue])
        ],
        g.path("Perception", 160, 369, 19, family="mono", weight=500, fill=blue),
    ]
    return _svg(
        1280, 420, "ObsSplat by LatrixLabs — Continuous space-time video super-resolution", "\n".join(body)
    )


def render_lucide_button(g: Outliner, key: str, theme_name: str) -> str:
    label, icon, primary = LUCIDE_BUTTONS[key]
    t = THEMES[theme_name]
    text_w = g.width(label, 14, family="sans", weight=500)
    w = round(40 + text_w + 15.5)
    if primary:
        fg = t["bg"]
        frame = f'<rect x="4" y="4" width="{w - 8}" height="36" rx="6" fill="{t["fg"]}"/>'
    else:
        fg = t["fg"]
        frame = f'<rect x="4.5" y="4.5" width="{w - 9}" height="35" rx="5.5" stroke="{t["border"]}"/>'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="44" viewBox="0 0 {w} 44" '
        f'fill="none" role="img" aria-label="{label}">\n'
        f"{frame}\n"
        f'<path d="{icon}" transform="translate(16 14) scale(0.6667)" stroke="{fg}" '
        f'stroke-width="2.25" stroke-linecap="round" stroke-linejoin="round"/>\n'
        f"{g.path(label, 40, 26.97, 14, family='sans', weight=500, fill=fg)}\n"
        "</svg>\n"
    )


def render_huggingface_button(g: Outliner, theme_name: str, label: str = "Hugging Face") -> str:
    """Render a height=44 Hugging Face themed button with Geist Sans and official yellow mark."""
    text_w = g.width(label, 14, family="sans", weight=500)
    w = round(42 + text_w + 15.5)
    t = THEMES[theme_name]
    frame = f'<rect x="4.5" y="4.5" width="{w - 9}" height="35" rx="5.5" stroke="{t["border"]}"/>'
    fg = t["fg"]
    logo_paths = []
    for fill, d, evenodd in HF_LOGO_PATHS:
        eo = ' fill-rule="evenodd" clip-rule="evenodd"' if evenodd else ""
        logo_paths.append(f'<path fill="{fill}"{eo} d="{d}"/>')
    logo = f'<g transform="translate(14.5 12.6) scale(0.212)">{"".join(logo_paths)}</g>'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="44" viewBox="0 0 {w} 44" '
        f'fill="none" role="img" aria-label="{label}">\n'
        f"{frame}\n"
        f"{logo}\n"
        f"{g.path(label, 42, 26.97, 14, family='sans', weight=500, fill=fg)}\n"
        "</svg>\n"
    )


def render_comparison(g: Outliner, t: dict[str, str]) -> str:
    """Pair measured values with their marks so the graph is readable without color."""
    fg, dim, blue, line = (t[key] for key in ("fg", "dim", "blue", "border"))
    svg = [
        f"<defs>{_shades(blue)}</defs>",
        _frame(800, 752, t),
        f'<path d="M32 405H768" stroke="{line}"/>',
    ]

    def label(
        text: str, x: float, y: float, color: str = fg, *, anchor: str = "start", mono: bool = False
    ) -> None:
        svg.append(
            g.path(text, x, y, 14, weight=500, family="mono" if mono else "sans", fill=color, anchor=anchor)
        )

    def heading(title: str, detail: str, y: int) -> None:
        svg.append(g.path(title, 32, y, 26, weight=550, tracking=-0.045, fill=fg))
        label(detail, 32, y + 25, dim)

    def grid(ticks: range, x: int, width: int, top: int, bottom: int) -> None:
        for tick in ticks:
            tx = x + width * (tick - ticks[0]) / (ticks[-1] - ticks[0])
            svg.append(f'<path d="M{tx} {top}V{bottom}" stroke="{line}" stroke-dasharray="3 4"/>')
            label(str(tick), tx, bottom + 19, dim, mono=True, anchor="middle")

    heading(
        "Reconstruction quality",
        "Adobe240 validation · 64 windows · ×4 spatial · PSNR-Y (dB), higher is better",
        44,
    )
    label("Input", 32, 108, dim)
    svg += [
        f'<rect x="466" y="99" width="8" height="8" stroke="{dim}" stroke-width="1.5"/>',
        f'<rect x="601" y="98" width="10" height="10" fill="{blue}"/>',
    ]
    for name, x, color in [("Clean-trained", 574, dim), ("ObsSplat", 679, blue), ("Gain", 768, dim)]:
        label(name, x, 108, color, anchor="end")
    grid(range(22, 35, 3), 122, 332, 114, 359)
    for i, (profile, ours, base) in enumerate(DEGRADATION_BOARD):
        y = 131 + i * 30
        label(profile, 32, y + 5)
        x0 = 122 + (base - 22) * 332 / 12
        x1 = 122 + (ours - 22) * 332 / 12
        # Separate only overlapping markers, preserving their exact horizontal positions.
        offset = 5 if abs(x1 - x0) < 10 else 0
        svg += [
            f'<path d="M{x0:.2f} {y + offset}L{x1:.2f} {y - offset}" stroke="{blue}" stroke-width="2"/>',
            f'<rect x="{x0 - 4:.2f}" y="{y + offset - 4}" width="8" height="8" fill="{t["bg"]}" stroke="{dim}" stroke-width="1.5"/>',
            f'<rect x="{x1 - 5:.2f}" y="{y - offset - 5}" width="10" height="10" fill="{blue}"/>',
        ]
        label(f"{base:.2f}", 574, y + 5, dim, mono=True, anchor="end")
        label(f"{ours:.2f}", 679, y + 5, blue, mono=True, anchor="end")
        delta = ours - base
        label(
            f"{delta:+.2f}".replace("-", "−"), 768, y + 5, fg if delta > 0 else dim, mono=True, anchor="end"
        )

    heading(
        "End-to-end throughput",
        "Host-to-host · uint8 RGB · IEEE FP32 geometry · frames per second, higher is better",
        450,
    )
    for x, device, fill in [(504, "GH200", blue), (633, "RTX 5090", "url(#s2)")]:
        svg.append(f'<rect x="{x}" y="436" width="20" height="14" fill="{fill}"/>')
        label(device, x + 28, 448)
    grid(range(0, 401, 100), 174, 552, 496, 669)
    for i, (workload, resolution, hopper, blackwell) in enumerate(WORKLOAD_THROUGHPUT):
        y = 522 + i * 60
        label(workload, 32, y - 2, mono=True)
        label(resolution, 32, y + 16, dim)
        for value, offset, fill in [(hopper, -18, blue), (blackwell, 4, "url(#s2)")]:
            width = value * 552 / 400
            svg.append(f'<rect x="174" y="{y + offset}" width="{width:.2f}" height="14" fill="{fill}"/>')
            label(f"{value:.1f}", 184 + width, y + offset + 12, mono=True)

    # The tiled workload is too small for the shared 400 FPS scale.
    label("×2 tiled · 720p to 1440p", 32, 726, dim)
    label(f"GH200  {TILED_1440P[0]:.2f} FPS", 374, 726, mono=True)
    label(f"RTX 5090  {TILED_1440P[1]:.2f} FPS", 768, 726, mono=True, anchor="end")
    return _svg(
        800, 752, "ObsSplat reconstruction quality and end-to-end inference throughput", "\n".join(svg)
    )


def _find_fonts(fonts_dir: Path | None) -> tuple[Path, Path]:
    candidates: list[Path] = []
    if fonts_dir is not None:
        candidates.append(fonts_dir)
    if env_dir := os.environ.get("LATRIX_FONTS_DIR"):
        candidates.append(Path(env_dir).expanduser())
    candidates.append(REPO_ROOT / "docs/node_modules/@fontsource-variable")

    for base in candidates:
        sans = base / "geist/files/geist-latin-wght-normal.woff2"
        mono = base / "geist-mono/files/geist-mono-latin-wght-normal.woff2"
        if sans.is_file() and mono.is_file():
            return sans, mono
    raise FileNotFoundError("Geist Sans and Mono not found. Run make -C docs install or pass --fonts-dir.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render all ObsSplat LatrixLabs brand banners, buttons, and comparison SVGs."
    )
    parser.add_argument(
        "--fonts-dir",
        type=Path,
        default=None,
        help="@fontsource-variable directory with Geist and Geist Mono",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "docs/_static",
        help="output root directory (writes brand/ and readme/)",
    )
    args = parser.parse_args()

    outliner = Outliner(*_find_fonts(args.fonts_dir))
    brand_dir = args.out_dir / "brand"
    readme_dir = args.out_dir / "readme"
    brand_dir.mkdir(parents=True, exist_ok=True)
    readme_dir.mkdir(parents=True, exist_ok=True)

    for theme, palette in THEMES.items():
        art = _art(palette)
        frames = brand_dir / f"frames-{theme}.svg"
        frames.write_text(_svg(680, 420, "Video frames at increasing resolution", art), encoding="utf-8")
        b_dst = brand_dir / f"banner-{theme}.svg"
        b_dst.write_text(render_banner(outliner, palette, art), encoding="utf-8")
        print(f"wrote {b_dst} ({b_dst.stat().st_size} bytes)")

        for key in LUCIDE_BUTTONS:
            btn_dst = readme_dir / f"button-{key}-{theme}.svg"
            btn_dst.write_text(render_lucide_button(outliner, key, theme), encoding="utf-8")
            print(f"wrote {btn_dst} ({btn_dst.stat().st_size} bytes)")

        hf_dst = readme_dir / f"button-huggingface-{theme}.svg"
        hf_dst.write_text(render_huggingface_button(outliner, theme, "Hugging Face"), encoding="utf-8")
        print(f"wrote {hf_dst} ({hf_dst.stat().st_size} bytes)")

        demo_dst = readme_dir / f"button-hf-demo-{theme}.svg"
        demo_dst.write_text(render_huggingface_button(outliner, theme, "HF Demo"), encoding="utf-8")
        print(f"wrote {demo_dst} ({demo_dst.stat().st_size} bytes)")

        c_dst = readme_dir / f"comparison-{theme}.svg"
        c_dst.write_text(render_comparison(outliner, palette), encoding="utf-8")
        print(f"wrote {c_dst} ({c_dst.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
