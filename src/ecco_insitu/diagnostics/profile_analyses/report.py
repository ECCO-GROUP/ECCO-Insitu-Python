"""
Profile analysis framework — report step.

Compile figures from ``ecco-insitu profile-analyze`` (and optionally
``ecco-insitu profile-compare``) into a single interactive HTML document.

    ecco-insitu profile-report --inputs <analyze_dir> [<compare_dir> ...]
                               --out <out_dir>
                               [--title "Run 20261021"]
                               [--flat]

The default output is an interactive single-page HTML with tab bars for
source / cost type / analysis.  Pass ``--flat`` to get the old sequential
HTML + PDF instead.

Structure of the interactive document:
  - Title bar with collapsible glossary and metadata
  - Three tab rows: source | cost type | analysis (01–14, in six groups)
  - Figure panel (selected combination) + description side panel
  - Outstanding issues and run metadata in collapsible side-panel sections
"""
import argparse
import base64
import hashlib
import html as _html
import json
import mimetypes
import re
import shutil
import subprocess
import sys
from pathlib import Path

import netCDF4
import numpy as np
import yaml

_CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'

_ANALYSIS_TITLES = {
    '01': 'Number of observations per month and depth band',
    '02': 'Global mean T and S vs depth',
    '03': 'Cost vs depth, three weight versions (final, nosf, true): ECCO\'s two terms (mean, anomaly) and the total misfit',
    '04': 'The ECCO mean term per bin set, and the offsets themselves, vs depth',
    '05': 'Cost per datum in units of the assumed error, (ref − obs)²/σ², vs depth, true weights: the ECCO anomaly term, the offset counted once per datum, and the total misfit',
    '06': 'Global mean cost per datum by depth range',
    '07': 'Global mean cost per datum vs time',
    '08': 'Total cost per month',
    '09': 'Vertically integrated (summed) cost per geodesic bin',
    '10': 'Vertically integrated cost per datum per geodesic bin',
    '11': 'Zonal mean cost per datum vs depth',
    '12': 'Histogram of per-datum cost',
    '13': 'Check: cost vs depth, data inside vs after the climatology\'s years',
    '14': 'Check: ECCO anomaly term with own vs pooled (cost_profiles.F) bin means',
}

_ANALYSIS_DESC = {
    '01': (
        'How many observations this obs class has, when and at what depth. Across: '
        'time, one column per month. Down: depth bands (finer near the surface). Each cell&rsquo;s color is the '
        'number of observations (values the chain kept, weight&nbsp;&gt;&nbsp;0) in that month and depth band, on a '
        'log scale: each step of the color bar is ten times more. White: none. Observations only, so it is the same '
        'for every cost type. Use it to see, for example, when Argo floats started reaching 2000&nbsp;m, or which years '
        'and depths a cost curve rests on few data.'
    ),
    '02': (
        'Mean observed T and S at each depth level, over all data of this obs class with '
        'weight&nbsp;&gt;&nbsp;0 (all years pooled). Observed values only: no reference or cost, so '
        'this figure is the same for every cost type. Levels with no data are left blank. '
        'Right panel: number of data at each level.'
    ),
    '03': (
        'Per weight version (colors), at every depth level <em>k</em>, four lines, <strong>all per datum of the level</strong>. '
        'The three ECCO lines are divided by |D<sub>k</sub>|, the level&rsquo;s data that are in a bin set (a geodesic bin '
        'and its offset; the data the anomaly term is defined for), so they add up exactly:'
        '<br>&bull; <strong>ECCO cost</strong> (thick solid): the ECCO mean term plus the ECCO anomaly term, the cost ECCO fits.'
        '<br>&bull; <strong>ECCO mean term</strong> (dotted): &Sigma;<sub>i</sub>&nbsp;<em>w&#772;</em><sub>i,k</sub>&nbsp;&middot;&nbsp;(V&#772;<sub>i,k</sub>&nbsp;&minus;&nbsp;'
        'V&#772;<sub>ref,i,k</sub>)&sup2;&nbsp;/&nbsp;|D<sub>k</sub>|, one term per geodesic bin <em>i</em>, with the bin weight '
        '<em>w&#772;</em>&nbsp;=&nbsp;1/max(<em>s</em>/<em>n</em>,&nbsp;<em>s</em>/9), <em>s</em>&nbsp;=&nbsp;mean(1/<em>w</em>) '
        '(as <code>cost_profiles.F</code>; V&#772;: time mean of the bin&rsquo;s data).'
        '<br>&bull; <strong>ECCO anomaly term</strong> (long dashes): mean over the data of '
        '<em>w</em>&nbsp;&middot;&nbsp;(V&prime;&nbsp;&minus;&nbsp;V&prime;<sub>ref</sub>)&sup2;, with '
        'V&prime;&nbsp;=&nbsp;V&nbsp;&minus;&nbsp;V&#772;<sub>i,k</sub> and '
        'V&prime;<sub>ref</sub>&nbsp;=&nbsp;V<sub>ref</sub>&nbsp;&minus;&nbsp;V&#772;<sub>ref,i,k</sub>.'
        '<br>&bull; <strong>total misfit</strong> (faint dashed), <strong>not part of ECCO&rsquo;s cost</strong>: mean over all data at the level '
        '(including the few with no geodesic bin, e.g. 1.4&times;10<sup>4</sup> of 4.4&times;10<sup>8</sup> in this run) of '
        '<em>w</em>&nbsp;&middot;&nbsp;(V&nbsp;&minus;&nbsp;V<sub>ref</sub>)&sup2;, the offset counted once per datum; for comparison. '
        'It is larger than ECCO&rsquo;s cost where bins hold many data, since ECCO counts a bin&rsquo;s offset as at most 9 data.'
        '<br>The bin means V&#772; are this obs class&rsquo;s own (see Terminology and Notes: our choice). '

        'Right panel: number of data at each level.'
    ),
    '04': (
        'The ECCO mean term seen per geodesic bin rather than per datum, and the offsets '
        'behind it. At each depth level <em>k</em>, over the bin sets of the level (bins with data there; this obs '
        'class&rsquo;s own bin means; <em>n</em> data in a bin set, |B<sub>k</sub>| bin sets, |D<sub>k</sub>| data):'
        '<br>&bull; <strong>left, the typical bin set&rsquo;s mean term</strong>, M<sub>k</sub>&nbsp;=&nbsp;(1/|B<sub>k</sub>|)&nbsp;'
        '&Sigma;<sub>B</sub>&nbsp;<em>w&#772;</em><sub>B</sub>&nbsp;<em>b</em><sub>B</sub>&sup2;, per weight version: how large a '
        'bin&rsquo;s long-term offset is in units of its own assumed error, '
        '<em>w&#772;</em>&nbsp;=&nbsp;1/max(<em>s</em>/<em>n</em>,&nbsp;<em>s</em>/9). Analysis&nbsp;03&rsquo;s mean-term line is the '
        'same sum divided by the level&rsquo;s data instead: M<sub>k</sub>/<em>n&#772;</em><sub>k</sub>, with '
        '<em>n&#772;</em><sub>k</sub>&nbsp;=&nbsp;|D<sub>k</sub>|/|B<sub>k</sub>| the mean number of data per bin set (hundreds near '
        'the surface). Look here to compare depths by how biased a typical bin is; look at analysis&nbsp;03 for how much the '
        'offsets weigh in ECCO&rsquo;s cost.'
        '<br>&bull; <strong>right, the offsets themselves</strong>, <em>b</em><sub>B</sub>&nbsp;=&nbsp;mean(V<sub>ref</sub>&nbsp;&minus;&nbsp;V) '
        'over the bin set&rsquo;s data, in &deg;C or psu (reference minus observation, the sign of the misfit everywhere on this site): '
        'the mean over the bin sets of |<em>b</em><sub>B</sub>| (solid) and of <em>b</em><sub>B</sub> (dashed; positive: the reference is '
        'warmer or saltier than the observations).'
        '<br>Right panel: the number of bin sets |B<sub>k</sub>|. Levels with fewer than 30 bin sets are not drawn.'
    ),
    '05': (
        '<strong>Two of analysis&nbsp;03&rsquo;s red lines</strong> (the <code>true</code> weights), on an axis of '
        'their own: at each depth level, the mean over its data of (&Delta;V/&sigma;)&sup2;, the ECCO anomaly term '
        '(solid; own bin means) and the total misfit (dashed; not part of ECCO&rsquo;s cost). With the true weight 1/&sigma;&sup2;, the value is the '
        'squared misfit in units of the assumed error: 1 means the observations are, on average, one &sigma; from '
        'the reference. '
        '<br>Dotted: <strong>the offset counted once per datum</strong>, &Sigma;<sub>B</sub>&nbsp;<em>n</em><sub>B</sub><em>b</em><sub>B</sub>&sup2;/<em>s</em><sub>B</sub> '
        'divided by the level&rsquo;s data: how large the mean error is, per datum, in units of &sigma;. It is the ECCO mean term '
        'without ECCO&rsquo;s cap of 9 (each bin set&rsquo;s mean term times <em>n</em><sub>B</sub>/min(<em>n</em><sub>B</sub>,&nbsp;9)), so it is not part of ECCO&rsquo;s cost. '
        'The anomaly term measures the model&rsquo;s error in the changes over time within each bin set, the dotted line its error in the time-mean state; '
        'the two add up to the total misfit, up to a small cross term (cost chapter, Proposition&nbsp;10 and Section&nbsp;7). '
        'How much the mean error counts in ECCO&rsquo;s cost, the ECCO mean term, and ECCO&rsquo;s cost itself are in analysis&nbsp;03, on the same per-datum scale. '
        'Right panel: number of data at each level.'
    ),
    '06': (
        'Mean (&Delta;V/&sigma;)&sup2; (<code>true</code> weights) over all data in each depth range: '
        '0&ndash;100, 0&ndash;250, 0&ndash;500, 0&ndash;700 and 0&ndash;2000&nbsp;m (each range starts at '
        'the surface): the ECCO anomaly term (own bin means) and the total misfit (not part of ECCO&rsquo;s cost).'
    ),
    '07': (
        'Cost per datum, (&Delta;V/&sigma;)&sup2; with &gamma; and sf removed (<code>true</code> '
        'weights), averaged over all data in each month of the record: the ECCO anomaly term (solid; own bin '
        'means) and the total misfit (dashed; not part of ECCO&rsquo;s cost). The ECCO mean term has no months.'
    ),
    '08': (
        'For each month of the record, the cost summed over every datum (all profiles and depth levels) '
        'of this obs class in that month, as the total misfit (not part of ECCO&rsquo;s cost), one line per weight version (<code>final</code>, '
        '<code>nosf</code>, <code>true</code>), log scale. Not an average: not divided by the number of '
        'data. Top panel: number of data per month. Dividing the <code>true</code> line by it gives '
        'analysis&nbsp;07 (total misfit).'
    ),
    '09': (
        'For each geodesic bin (10,242 bins of roughly equal area): the sum of <em>w</em>&nbsp;&middot;&nbsp;'
        '(V&nbsp;&minus;&nbsp;V<sub>ref</sub>)&sup2; over every profile in the bin and every depth level of '
        'those profiles, all years, <code>final</code> weights, total misfit. Each datum counts with its own '
        'weight <em>w</em> only: depth levels are not weighted by layer thickness. '
        '<strong>Second figure, thickness weighted:</strong> for each profile, '
        '&Sigma;<sub>k</sub>&nbsp;<em>c<sub>k</sub></em>&nbsp;&Delta;z<sub>k</sub>&nbsp;/&nbsp;&Sigma;<sub>k</sub>&nbsp;&Delta;z<sub>k</sub> '
        'over the profile&rsquo;s non-empty levels <em>k</em> (<em>c<sub>k</sub></em> its cost at level '
        '<em>k</em>, &Delta;z<sub>k</sub> the layer thickness: edges halfway between levels, the top edge at the '
        'surface), then summed over the profiles in the bin (whole profile only). <strong>Depth</strong> row: '
        'the same map for the data in one depth band only (our choice of bands; see Notes). Maps: '
        'equal-area global map starting at the western tip of Australia, and north and south polar '
        'stereographic maps. Bins with no data are blank. The color scale ends at the 98th percentile; '
        'higher values use the top color. Click a figure to see it full width.'
    ),
    '10': (
        'For each geodesic bin: the cost summed over all depth levels and data, divided by the number '
        'of data (cost per datum), <code>true</code> weights, total misfit. Bottom row: the number of profiles in '
        'each bin (the &ldquo;n&rdquo; behind the per-datum values; for a depth band, profiles with at least one '
        'datum in it). <strong>Cost</strong> row: the ECCO mean term (per bin, averaged over the bin&rsquo;s levels), '
        'the ECCO anomaly term, or the total misfit. <strong>Depth</strong> row: per depth band (total misfit); for any '
        'depth, cost part or 5-year period use the <strong>Cost map explorer</strong> (top right). Bins with no data are blank. The color '
        'scale ends at the 98th percentile; higher values use the top color. Click a figure to see it full width.'
    ),
    '11': (
        'Cost per datum (<code>true</code> weights) in 5&deg; latitude bands at each depth level, all three parts on the '
        'same footing, as analysis&nbsp;03: each part summed over the geodesic bins whose centers are in the band and divided '
        'by the band&rsquo;s data at the level (the ECCO terms by the data in a bin set, the total misfit by all), so in a band '
        'the ECCO mean term plus the ECCO anomaly term is ECCO&rsquo;s cost per datum. A datum is in the band of its bin&rsquo;s '
        'center, as its bin&rsquo;s mean term is. <strong>Cost</strong> row: which part. One color scale for the three, ending '
        'at the 98th percentile; higher values use the top color. '
        'Right panel: number of data at each level.'
    ),
    '12': (
        'Distribution of log&#x2081;&#x2080; of each datum&rsquo;s cost (total misfit), one line per weight '
        'version, normalized to sum to 1. For <code>true</code>, 0 means the datum is 1&sigma; from the '
        'reference and 2 means 10&sigma;. Dotted line: cost&nbsp;=&nbsp;100, step&nbsp;06&rsquo;s '
        'single-datum QC limit against climatology. The histogram covers costs from 10<sup>&minus;4</sup> to 10<sup>5</sup>; '
        'the legend gives the number of data outside that range or with cost 0, which are not shown.'
    ),
    '13': (
        'As analysis&nbsp;05 '
        '(cost per datum vs depth, <code>true</code> weights), but with the data split by year: data '
        'from the years the climatology covers (blue; WOA23 here averages 1991&ndash;2020) and data from '
        'after them (red, labeled with the class&rsquo;s own last year), the ECCO anomaly term (solid) and the total misfit (dashed). '
        'The legend gives each line&rsquo;s '
        '0&ndash;2000&nbsp;m mean. Data from after the climatology&rsquo;s years can&rsquo;t be in it, so '
        'comparing the two shows how much of the fit to climatology is because the climatology was built '
        'from the same data. Shown for every cost type; for the models the split is just by year. Only made '
        'for obs classes with data after the climatology&rsquo;s years. Right panel: number of data, '
        'by period. Both periods use the same bin offsets (time means over all years): the anomaly term of a datum in '
        'one period is still <em>w</em>(<em>r</em>&nbsp;&minus;&nbsp;<em>b</em>)&sup2; with <em>b</em> the all-years mean misfit of its bin set, '
        'so a period whose mean misfit differs from <em>b</em> has a larger anomaly term.'
    ),
    '14': (
        'The ECCO anomaly term (cost per datum, <code>true</code> '
        'weights) computed two ways: with this obs class&rsquo;s own bin means (blue; what the other analyses '
        'show) and with bin means pooled over all obs classes (red; what ECCO v4r6&rsquo;s '
        '<code>cost_profiles.F</code> does, and equal to <code>ecco-insitu model-cost</code> for vs V4r6). '
        'The total misfit for reference (dashed). The pooled version&rsquo;s mean term covers all classes together, so '
        'it can&rsquo;t be shown per class; its total is under Metadata.'
    ),
}
# the analyses in groups, in the order of the tabs: (group name, its analyses)
ANALYSIS_GROUPS = (
    ('The data', ('01', '02')),
    ('Cost vs depth', ('03', '04', '05', '06')),
    ('Cost vs time', ('07', '08')),
    ('Cost in space', ('09', '10', '11')),
    ('Distribution', ('12',)),
    ('Checks and variants', ('13', '14')),
)
# short names for the analysis buttons (written slanted above them); the full titles are in _ANALYSIS_TITLES
_ANALYSIS_SHORT = {
    '01': 'obs counts', '02': 'mean T, S', '03': 'cost vs depth', '04': 'mean term per bin', '05': 'cost in σ units',
    '06': 'depth ranges', '07': 'cost vs time', '08': 'total cost', '09': 'map (sum)', '10': 'map (per datum)',
    '11': 'zonal mean', '12': 'histogram', '13': 'clim. years split', '14': 'own vs pooled',
}

_GLOSSARY_HTML = """
<p><strong>Weights and &sigma;.</strong> Every observation (one value of T or S at one depth level) has its own weight
<em>w</em>, and its cost is <em>w</em>&nbsp;&middot;&nbsp;(&Delta;V)&sup2;. ECCO splits that into an anomaly term and a mean term
(see Cost parts below) and sums them. Every cost in this report is a mean of a per-observation cost (over the data at a depth,
in a month, in a bin), except the ECCO mean term, which is one value per bin and level. The processing chain builds <em>w</em> = &gamma;&nbsp;&middot;&nbsp;sf&nbsp;/&nbsp;&sigma;&sup2;
in three steps:</p>
<table class="gloss-table">
<tr><th>Step</th><th>Factor</th><th>What it is</th></tr>
<tr><td>04</td><td>1/&sigma;&sup2;</td><td>&sigma; is the <em>assumed error</em> of the observation: how far from the reference it is expected to
  be, not the instrument&rsquo;s accuracy (Argo sensors: about 0.002&nbsp;&deg;C; &sigma; for T here: about 0.9&nbsp;&deg;C near the
  surface, 0.25&nbsp;&deg;C at 500&ndash;1000&nbsp;m, 0.1&nbsp;&deg;C at depth). It is a derived field, a map per depth (see below).</td></tr>
<tr><td>10</td><td>&gamma;</td><td>The area of the profile&rsquo;s model grid cell over the largest cell&rsquo;s area (0&ndash;1), so that small
  high-latitude cells don&rsquo;t count more than large ones.</td></tr>
<tr><td>11</td><td>sf</td><td>The spatial scaling factor (0&ndash;1, about 1/n for n profiles in a geodesic bin and month), so that
  densely sampled places and times don&rsquo;t dominate the cost.</td></tr>
</table>
<p><strong>Where &sigma; comes from.</strong> Between 60&deg;S and 60&deg;N: the ECCO uncertainty fields on the model grid
(<code>Theta_/Salt_sigma_smoothed_method_02_masked_merged_capped_extrapolated.bin</code>, the files of the original MATLAB
chain; 50 levels, interpolated to each profile&rsquo;s depths). North of 60&deg;N: an Arctic file made for this chain, the
expected RMS difference between Arctic observations and the climatology (bias included), estimated per 100&nbsp;km cell
from 1992&ndash;2023 observations and smoothed toward its neighbors. South of 60&deg;S: for now, a constant
(10&nbsp;&deg;C, 5&nbsp;psu), which makes those observations count very little. S has a floor of 0.005&nbsp;psu.</p>
<p><strong>Weight versions</strong>: the figures show the cost with three choices of <em>w</em>. All use the same misfit
&Delta;V&nbsp;=&nbsp;V&nbsp;&minus;&nbsp;V<sub>ref</sub>, squared, so its sign doesn&rsquo;t matter here. Analysis&nbsp;03 draws all three; analysis&nbsp;05 is
its <code>true</code> lines alone.</p>
<table class="gloss-table">
<tr><th>Label</th><th>Cost per datum</th><th>Meaning</th></tr>
<tr><td><code>final</code></td><td>&gamma; &middot; sf &middot; (&Delta;V/&sigma;)&sup2;</td>
    <td>As ECCO weights it: area factor &gamma; and step-11 spatial scaling factor sf both kept</td></tr>
<tr><td><code>nosf</code></td><td>&gamma; &middot; (&Delta;V/&sigma;)&sup2;</td>
    <td>sf removed, &gamma; kept</td></tr>
<tr><td><code>true</code></td><td>(&Delta;V/&sigma;)&sup2;</td>
    <td>&gamma; and sf removed: &ldquo;cost per datum&rdquo; (all factors removed)</td></tr>
</table>
<p>&gamma; and sf are both between 0 and 1, so <code>true</code> &ge; <code>nosf</code> &ge; <code>final</code>. Example: PFL T against
the model at 240&nbsp;m: 0.19 (final), 0.68 (nosf), 1.04 (true). <code>final</code> is small because sf and &gamma; shrink the
weights, not because the fit is better; <code>true</code> is the one to read as &ldquo;how many &sigma; off&rdquo;.</p>

<p><strong>Cost parts</strong>. ECCO&rsquo;s cost is the anomaly term plus the mean term (V4r6&rsquo;s published settings:
<code>ALLOW_PROFILES_SAMPLESPLIT_COST</code> in <code>PROFILES_OPTIONS.h</code>; <code>cost_profiles.F</code> computes only these two,
and <code>profiles_cost_final</code> adds them to the total); the total misfit is shown for comparison and isn&rsquo;t part of ECCO&rsquo;s
fit. V5r1&rsquo;s settings are not known; assumed the same.</p>
<table class="gloss-table">
<tr><th>Label</th><th>Meaning</th></tr>
<tr><td>ECCO mean term</td>
    <td>Per geodesic bin <em>i</em> and level <em>k</em>, with V&#772;<sub>i,k</sub> and V&#772;<sub>ref,i,k</sub> the time means over
        the bin&rsquo;s data (all years and months pooled):
        <em>w&#772;</em>&nbsp;&middot;&nbsp;(V&#772;&nbsp;&minus;&nbsp;V&#772;<sub>ref</sub>)&sup2;, with
        <em>w&#772;</em>&nbsp;=&nbsp;1&nbsp;/&nbsp;max(<em>s</em>/<em>n</em>,&nbsp;<em>s</em>/9), <em>s</em>&nbsp;=&nbsp;mean(1/<em>w</em>),
        <em>n</em>&nbsp;=&nbsp;number of data. One value per bin and level. On a depth plot (analysis&nbsp;03) it is shown per datum
        of the level, &Sigma;<sub>i</sub>&nbsp;J<sub>i,k</sub>&nbsp;/&nbsp;|D<sub>k</sub>|, so it adds to the anomaly term; the explorer&rsquo;s
        maps show it per bin and level, to compare bins.</td></tr>
<tr><td>ECCO anomaly term</td>
    <td>Per datum: <em>w</em>&nbsp;&middot;&nbsp;((V&nbsp;&minus;&nbsp;V&#772;)&nbsp;&minus;&nbsp;(V<sub>ref</sub>&nbsp;&minus;&nbsp;V&#772;<sub>ref</sub>))&sup2;,
        the misfit with its bin&rsquo;s long-term offset removed.</td></tr>
<tr><td>total misfit (not in ECCO)</td>
    <td>Per datum: <em>J</em> = <em>w</em>&nbsp;&middot;&nbsp;(V&nbsp;&minus;&nbsp;V<sub>ref</sub>)&sup2;, the offset included (the
        &ldquo;unsplit&rdquo; cost; in links and files <code>unsplit</code>). Not part of ECCO&rsquo;s cost.</td></tr>
</table>
<p><strong>Which data make the bin means:</strong> in this report, this obs class&rsquo;s own data
(our choice, 2026-10-29; see Notes). <code>cost_profiles.F</code> pools all obs classes instead: that
version is analysis&nbsp;14, and it equals <code>ecco-insitu model-cost</code> for vs V4r6.</p>

<p><strong>Cost types</strong>: what V<sub>ref</sub> is.</p>
<table class="gloss-table">
<tr><th>Label</th><th>Meaning</th></tr>
<tr><td><code>vs_clim</code></td><td>WOA23 climatology (<code>prof_Vclim</code>) at the profile&rsquo;s location and depths</td></tr>
<tr><td><code>vs V4r6</code></td>
    <td>The ECCO v4r6 model: its <strong>monthly-mean</strong> THETA/SALT sampled at the profile&rsquo;s grid cell
        (LLC90, about 1&deg;), month and depths (approximate: not the model&rsquo;s own value at the profile&rsquo;s
        time). The last field is December 2025, so later profiles have no model value.</td></tr>
<tr><td><code>vs V5r1</code></td>
    <td>The ECCO V5r1 model, the same way, on its finer grid (LLC270, about 1/3&deg;): each profile is compared with the
        model cell nearest the profile itself. Also ends December 2025. The profiles, bins and &sigma; are the same as for
        V4r6, so the two compare directly.</td></tr>
<tr><td><code>compare V4r6 and V5r1</code></td>
    <td>The two models side by side, for the analyses where that makes sense: line plots (03, 05, 06, 07) draw both
        models (V4r6 blue, V5r1 orange); maps (10) and zonal sections (11) show V5r1 &minus; V4r6 of the cost per datum
        (red: V5r1 fits worse there, blue: better), on a scale centered on 0. The Cost map explorer has the same comparison
        for any depth, years and region, and also the <em>model difference</em>: V5r1&rsquo;s value minus V4r6&rsquo;s in
        &deg;C or psu, compared at the places and times of the observations (not a cost).</td></tr>
</table>
<p><strong>Axes:</strong> within each obs class, a given figure uses the same axis and color ranges in every cost type.
Figure titles name the cost type. Controls that don&rsquo;t change the selected figure are grayed out (cost type for
analysis&nbsp;02). Switching obs class keeps the selected cost type and analysis. Every obs class has the same figures
and layout; a variable a class doesn&rsquo;t measure (salinity for XBT) gets an empty panel labeled &ldquo;no S data&rdquo;.</p>
<p><strong>The analyses in groups</strong> (named under the buttons): the data (01, 02); cost against depth (03&ndash;06);
cost against time (07, 08); cost in space (09&ndash;11); the distribution of the cost per datum (12); checks and variants
(13, 14). Analysis&nbsp;13 splits the data into the years the climatology covers and the years
after; the climatology&rsquo;s years are read from the climatology file of the run.</p>
"""


def _xbt_max_depth(meta):
    """The run's chain.xbt_max_depth from its run_config.yaml; 'absent' if the setting predates it."""
    run = meta.get('run')
    cfg = Path(run).parent / 'documentation' / 'run_config.yaml' if run else None
    if not cfg or not cfg.exists():
        return None
    chain = (yaml.safe_load(cfg.read_text()) or {}).get('chain', {})
    return chain.get('xbt_max_depth', 'absent')


def _xbt_cap_status(metas):
    depths = {_xbt_max_depth(m) for _, m in metas}
    if depths == {2900}:
        return '<strong>Applied in this run.</strong>'
    if depths <= {'absent'}:
        return ('<strong>Not applied in this run</strong> (made before the cap existed): these 10 values '
                'are in the costs shown here.')
    return "Applied in some runs of this report and not others; see each run&rsquo;s <code>run_config.yaml</code>."


def _split_rows(meta):
    """(cost type, source, V, unsplit, split, split_own) for 0–2000 m, true weights, from one run's NetCDF."""
    out = Path(meta.get('out', ''))
    rows = []
    for ct in meta.get('cost_types', []):
        for f in sorted(out.glob(f'*/analysis_*_{ct}.nc')):
            with netCDF4.Dataset(f) as nc:
                nc.set_auto_mask(False)
                for V in ('T', 'S'):
                    names = [f'a06__a__{V}__{sp}__true__by_depth_range' for sp in ('unsplit', 'split', 'split_own')]
                    if not all(n in nc.variables for n in names):
                        continue
                    v = [float(nc[n][-1]) for n in names]
                    if all(np.isfinite(v)):
                        rows.append((ct, f.parent.name, V, *v))
    return rows


def _split_comparison_html(metas):
    """Notes section: pooled (ECCO) split vs own-class split, per obs class, measured from the saved results."""
    parts = []
    for name, meta in metas:
        rows = _split_rows(meta)
        if not rows:
            continue
        body = ''.join(
            f'<tr><td>{ct}</td><td>{src}</td><td>{V}</td><td>{u:.3f}</td><td>{sp:.3f}</td><td>{own:.3f}</td>'
            f'<td>{sp - own:+.3f}</td><td>{(sp - own) / own * 100:+.0f}%</td></tr>'
            for ct, src, V, u, sp, own in rows)
        parts.append(f'<p><em>{_html.escape(name)}</em></p><table class="gloss-table notes-table">'
                     '<tr><th>cost type</th><th>obs class</th><th>var</th><th>total misfit</th><th>pooled</th>'
                     '<th>own</th><th>pooled &minus; own</th><th>relative</th></tr>' + body + '</table>')
    if not parts:
        return ''
    return f"""
<h3 id="n-split">5. Pooled vs own-class split (anomaly term)</h3>
<p>Mean cost per datum, (&Delta;V/&sigma;)&sup2; (<code>true</code> weights), over 0&ndash;2000&nbsp;m, from analysis 06.
<code>pooled</code> removes the mean misfit of all obs classes pooled (as <code>cost_profiles.F</code>; analysis 14);
<code>own</code> removes the class&rsquo;s own mean (every other analysis).</p>
{''.join(parts)}
<p><strong>What the difference means.</strong> The gap between pooled and own is the
extra cost from a class&rsquo;s own mean misfit differing from the shared one, i.e. its offset relative to the
other instruments in the same bins. In both runs pooled &ge; own for every class
(expected but not guaranteed, since the cost is weighted and the mean is not).</p>
<ul>
<li><strong>Argo (PFL)</strong> differs by about 1%: Argo has most of the data, so the pooled mean is largely Argo&rsquo;s own.</li>
<li><strong>ITP</strong> differs by 1&ndash;2%, probably because few other classes sample its Arctic bins (inferred).
<strong>Moorings</strong>: 2&ndash;6%.</li>
<li><strong>CTD, gliders, XBT and MEOP</strong> differ most: 5&ndash;17% against the model and 7&ndash;21% against
climatology, MEOP salinity the most. Their mean misfit departs from the shared one (inferred: instrument offsets,
or sampling different seasons and years within a bin).</li>
<li>For most classes the gap is larger against climatology than against the model.</li>
</ul>
<p>The percentages above are from these two runs; the causes are inferences and haven&rsquo;t been checked.</p>
"""


def _year_rows(meta):
    """(cost type, source, V, unsplit in/after, split in/after, n in/after) over 0–2000 m, true weights."""
    out = Path(meta.get('out', ''))
    rows = []
    for ct in meta.get('cost_types', []):
        for f in sorted(out.glob(f'*/analysis_*_{ct}.nc')):
            with netCDF4.Dataset(f) as nc:
                nc.set_auto_mask(False)
                if 'a13__a__T__unsplit__true__in_clim_years__mean_depth' not in nc.variables:
                    continue
                top = nc['depth_m'][:] <= 2000
                for V in ('T', 'S'):
                    vals, ns = [], []
                    for sp in ('unsplit', 'split_own'):
                        for pe in ('in_clim_years', 'after_clim_years'):
                            m = nc[f'a13__a__{V}__{sp}__true__{pe}__mean_depth'][:]
                            c = nc[f'a13__a__{V}__{sp}__true__{pe}__count_depth'][:]
                            n = int(c[top].sum())
                            vals.append(float(np.nansum(m[top] * c[top]) / n) if n else np.nan)
                            ns.append(n)
                    if ns[0] and ns[1]:
                        rows.append((ct, f.parent.name, V, *vals, ns[0], ns[1]))
    return rows


def _year_split_html(metas):
    """Notes section: cost per datum in vs after the climatology's years, per obs class."""
    parts = []
    for name, meta in metas:
        rows = _year_rows(meta)
        if not rows:
            continue
        y0, y1 = meta.get('clim_years', [1991, 2020])
        body = ''.join(
            f'<tr><td>{ct}</td><td>{src}</td><td>{V}</td><td>{ui:.2f}</td><td>{ua:.2f}</td>'
            f'<td>{(ua - ui) / ui * 100:+.0f}%</td><td>{si:.2f}</td><td>{sa:.2f}</td>'
            f'<td>{ni / 1e6:.1f}M / {na / 1e6:.2f}M</td></tr>'
            for ct, src, V, ui, ua, si, sa, ni, na in rows)
        parts.append(f'<p><em>{_html.escape(name)}</em> (climatology years {y0}&ndash;{y1})</p>'
                     '<table class="gloss-table notes-table"><tr><th>cost type</th><th>obs class</th><th>var</th>'
                     f'<th>total misfit {y0}&ndash;{y1}</th><th>total misfit after</th><th>change</th>'
                     f'<th>ECCO anomaly term {y0}&ndash;{y1}</th><th>anomaly term after</th><th>data in / after</th></tr>'
                     + body + '</table>')
    if not parts:
        return ''
    return f"""
<h3 id="n-year">6. Year split (analysis 13)</h3>
<p>Mean cost per datum, (&Delta;V/&sigma;)&sup2; (<code>true</code> weights), over 0&ndash;2000&nbsp;m, for data from the
climatology&rsquo;s years and from after them.</p>
{''.join(parts)}
<p><strong>Reading it</strong> (run 20261027_142247): for almost every class the cost is higher after 2020, and it
rises by a similar amount <em>against the model as against climatology</em> (e.g. Argo T total misfit +17% vs climatology,
+13% vs model; Argo S +15% and +19%). So the higher post-2020 cost against climatology is mostly not because the
climatology lacks those years: data after 2020 are harder to fit for both references (inferred causes: ocean change
since 2020, and a different mix of floats and regions; not checked). Exceptions: XBT and MEOP T split are slightly
lower after 2020. MEOP S has no data after 2020.</p>
"""


def _excluded_note(metas):
    """The loud box at the top of the notes (and above the figures): areas left out of the model costs."""
    areas = next((m.get('model_excluded_areas') for _, m in metas if m.get('model_excluded_areas')), None)
    if not areas:
        return ''
    return (
        '<div class="excl-note"><strong>&#9888; The Black Sea is left out of the model costs.</strong> '
        f'Profiles in the {", ".join(areas[:-1])} and {areas[-1]} are <b>not counted</b> in any cost against V4r6 or V5r1 (every analysis, '
        'map, explorer view and the chatbot); the climatology costs and analysis&nbsp;02 keep them. Why: ECCO V5r1&rsquo;s Black '
        'Sea is far too warm at depth (about 13.6&nbsp;&deg;C at 1,200&nbsp;m against about 8.9&nbsp;&deg;C observed), so it alone was '
        '<b>25&nbsp;%</b> of the CTD cost against V5r1 from 0.3&nbsp;% of the bins (Argo: 6&nbsp;%), and it hid the rest of the '
        'comparison. V4r6 has no Black Sea, so leaving it out keeps the two models comparable. A choice for this demo '
        '(2026-11-08): to keep the Black Sea, set <code>MODEL_EXCLUDED_AREAS = ()</code> in <code>compute.py</code> and re-run '
        'the analysis.</div>')


def _notes_html(metas):
    """The notes & errata page: interpretation, data notes, open decisions, and corrections."""
    return f"""
<h2>Notes &amp; errata</h2>
{_excluded_note(metas)}
<p class="notes-lede">This run&rsquo;s findings, open decisions and corrections. How to use the pages and how the
attribution tools work: the <a href="guide.html">Guide</a>. The math of the cost, its two terms and every average
shown here: the cost chapter, <a href="../docs/cost_terms.pdf" target="_blank" rel="noopener">with proofs</a> or
<a href="../docs/cost_terms_summary.pdf" target="_blank" rel="noopener">without</a> (PDF, in a new tab).</p>
<p class="notes-toc">On this page: <a href="#n-read">1. Reading the figures</a> &middot; <a href="#n-data">2. Data notes</a> &middot;
<a href="#n-open">3. Open decisions</a> &middot; <a href="#n-err">4. Errata and known limitations</a> &middot; <a href="#n-split">5. Pooled vs own split</a>
&middot; <a href="#n-year">6. Year split</a></p>

<h3 id="n-read">1. Reading the figures</h3>
<ul>
<li><strong>Analysis 02</strong> is a sanity check on the data itself, e.g. it would show a double
potential-temperature conversion.</li>
<li><strong>ECCO anomaly term vs total misfit:</strong> where the anomaly term is much lower than the total misfit, most
of the misfit is a steady offset at that location (bias) rather than variation over time; ECCO counts that offset in its
mean term. The anomaly term can exceed the total misfit in individual months where the anomaly runs against the long-term
bias.</li>
<li><strong>Analyses 03 and 05:</strong> a level with large cost means persistent disagreement there, from the
ocean or from data problems. With <code>true</code> weights, values near 1 match the assumed errors &sigma;;
values well above 1 suggest &sigma; is too small at those depths (or bad data).</li>
<li><strong>Analysis 07 vs 08:</strong> 07 is per datum, so it tracks fit quality; 08 is a sum, so it also rises
and falls with the number of observations (top panel of 08).</li>
<li><strong>Analysis 09 is dominated by the upper ocean.</strong> The vertical sum counts every depth level equally,
and the 97 levels are 2&ndash;5&nbsp;m apart near the surface (23 levels in the top 100&nbsp;m) but 200&nbsp;m apart
below 2000&nbsp;m (6 levels in 2000&ndash;3000&nbsp;m). The thickness-weighted version (second analysis&nbsp;09
figure) gives each level its layer thickness instead, so a 200&nbsp;m deep layer counts about 70 times a 3&nbsp;m
surface layer.</li>
<li><strong>Analysis 13</strong> splits the data by year. Data from after the climatology&rsquo;s
years (WOA23 1991&ndash;2020) can&rsquo;t have been used to build it, so a much lower vs_clim cost for the older data
than for the newer would suggest the climatology fits partly because it contains those data. Other causes of a
difference between periods: real change in the ocean, and a different mix of instruments and regions (compare the
count panel).</li>
<li><strong>Use the count panels.</strong> A high mean cost at a depth with few data (right-hand panels) can
come from one region.</li>
<li><strong>Analysis 09 vs 10:</strong> 09 is high where there is a lot of data or poor fit; 10 removes the
data-count effect. A region high in 10 but not in 09 has few, poorly fit observations.</li>
<li><strong>Analysis 11</strong> shows whether misfit is concentrated in latitude bands (fronts, ice edges)
or depths.</li>
<li><strong>Analysis 12:</strong> most data should lie well left of the QC line; a heavy right tail or a
second peak suggests outliers.</li>
</ul>

<h3 id="n-data">2. Data notes</h3>
<p><strong>Deep XBT values are Mediterranean.</strong> In run 20261027_142247, weighted XBT T values below
2200&nbsp;m are all in the Mediterranean (13 values, 2200&ndash;2800&nbsp;m, T&nbsp;&asymp;&nbsp;12.9&ndash;13.9&nbsp;&deg;C),
where the deep water stays near 13&nbsp;&deg;C to the bottom. Between 2000 and 2200&nbsp;m, 27 of 187 values
are Mediterranean. These are valid observations (the 7 values near 2400&nbsp;m were within 0.01&ndash;0.31&nbsp;&deg;C of local
climatology in an earlier check), but at those depths the XBT &ldquo;global&rdquo; mean in analysis 02 is a Mediterranean mean.</p>

<p><strong>XBT values at exactly 3000&nbsp;m (KI-21).</strong> 10 weighted XBT T values at exactly
3000&nbsp;m, in 12 casts from two ships (1994&ndash;95, south of Tasmania and south of Japan). In WOD these
casts have only coarse levels with T to 0.1&nbsp;&deg;C, and one is listed as a T-7 XBT (rated to about
760&nbsp;m), so they are probably not real measurements at that depth (inferred). They are
0.6&ndash;2.7&nbsp;&deg;C warmer than local climatology; the WOD flags catch only 1 of the 12. Rule
(<code>chain.xbt_max_depth</code>&nbsp;=&nbsp;2900): step&nbsp;06 zeroes XBT values deeper than 2900&nbsp;m,
which removes these 10 values and nothing else. {_xbt_cap_status(metas)}</p>

<p><strong>Argo (PFL) cost below 2000&nbsp;m, vs V4r6</strong> (run 20261027_142247, <code>true</code> weights,
total misfit). Below 2000&nbsp;m only Deep Argo floats remain: 1.25&nbsp;million data at 2000&nbsp;m, 29&nbsp;thousand
at 2200&nbsp;m, 10&nbsp;thousand at 2600&nbsp;m, in a few regions. So the mean there describes those regions, not the
globe.</p>
<ul>
<li><strong>T, 2200&ndash;2400&nbsp;m</strong> (cost per datum 0.93&ndash;1.03 vs about 0.64 just above): 18% of the
data are in the subpolar North Atlantic (40&ndash;70&deg;N, 60&deg;W&ndash;0&deg;) and carry 44% of the cost; there
the model is on average 0.16&nbsp;&deg;C warmer than the observations, and the cost per datum is 2.4 against the
model and 1.1 against climatology.</li>
<li><strong>S, 2600&ndash;3000&nbsp;m</strong> (0.67&ndash;0.73 vs climatology&rsquo;s 0.09&ndash;0.10): 68% of the
cost is in the southwest Pacific (30&ndash;45&deg;S, 150&ndash;180&deg;W), where the model is on average 0.016&nbsp;psu
saltier than the observations. The assumed error &sigma; there is small (median 0.014&nbsp;psu), so small offsets
give large cost.</li>
<li>The split cost removes most of it (T split 0.25 at 2200&ndash;2400&nbsp;m), so it is a steady regional offset
between the model and the floats rather than variability.</li>
<li><strong>Is climatology better only because it contains these floats?</strong> Tested: WOA23 here averages
1991&ndash;2020, so floats from 2021 on can&rsquo;t be in it. Splitting the same regions by year (cost per datum
against model / against climatology):
<table class="gloss-table notes-table">
<tr><th></th><th>2020 and earlier</th><th>2021 and later</th></tr>
<tr><td>T, N Atlantic, 2200&ndash;2400&nbsp;m</td><td>1.77 / 0.90</td><td>2.69 / 1.24</td></tr>
<tr><td>S, SW Pacific (30&ndash;45&deg;S, 150&deg;E&ndash;120&deg;W), 2600&ndash;3000&nbsp;m</td><td>1.53 / 0.07</td><td>1.40 / 0.21</td></tr>
</table>
Climatology still fits the newer floats far better than the model, so its good fit isn&rsquo;t only from
containing them. The offset is in the model: on average the model is 0.17&nbsp;&deg;C warmer (N Atlantic T) and
0.016&nbsp;psu saltier (SW Pacific S) than floats from 2021 on, against 0.10&nbsp;&deg;C and 0.001&nbsp;psu for
climatology. For N Atlantic T, both fits get worse after 2020, which fits a change in the deep water over
time (inferred). The &sigma; values and the monthly-mean approximation also affect these numbers; not checked
separately.</li>
</ul>

<p><strong>Near-zero cost south of 60&deg;S.</strong> South of 60&deg;S the chain uses a temporary constant
&sigma; of 10&nbsp;&deg;C and 5&nbsp;psu (high-latitude &sigma; rule; in this run the median Argo &sigma; is
10&nbsp;&deg;C and 5&nbsp;psu there, against 0.65&nbsp;&deg;C and 0.09&nbsp;psu at |lat|&nbsp;&lt;&nbsp;50&deg;), so costs
there are close to zero and show as a pale ring on the maps. This is intentional for now, not missing data.</p>

<p><strong>ITP outside the Arctic.</strong> In run 20261027_142247, 444 of 34,875 weighted ITP profiles are in the
Southern Ocean (Weddell Sea near 74&deg;S 33&deg;W, Amundsen Sea near 78&deg;S 110&deg;W), and 4 are on the US coasts
(near 42&deg;N 71&deg;W and 43&deg;N 122&deg;W; probably test casts before deployment, inferred). They show as small
patches on the ITP maps.</p>

<p><strong>WOD quality flags.</strong> WOD gives a quality flag for every value at its standard depths
(0&nbsp;=&nbsp;accepted, 1&ndash;9&nbsp;=&nbsp;rejected). The UCSD input files (<code>Interp_Profiles</code>)
don&rsquo;t carry them: earlier deliveries had <code>prof_Tflag</code> filled with zeros, and the current files
have no flag variable (confirmed by UCSD, 2026-10-26). ECCO v4r6&rsquo;s files do carry them: on matching XBT
casts, v4r6&rsquo;s <code>prof_Tflag</code> equals WOD&rsquo;s standard-level flags from WOD&rsquo;s 2018 export
100% of the time, so the original MATLAB chain most likely took them from WOD (inferred). The chain now does
the same: it reads WOD&rsquo;s standard-level files from NCEI, matches each profile by its WOD cast number in
<code>prof_descr</code>, maps the flags to our 97 depths, and step&nbsp;06 zeroes the weight wherever a flag is
above 0. On the same casts, 99.4% of our flags agree with v4r6&rsquo;s. This applies to the WOD obs classes
(CTD/OSD, XBT, mooring, glider), not to Argo, ITP or MEOP. Effect on XBT T: (&Delta;V/&sigma;)&sup2; went from
0.943 (run 20261021, no flags) to 0.808 (run 20261027), against v4r6&rsquo;s 0.802; the remaining gap in the
<code>final</code> cost (0.194 vs 0.170) is in &gamma; and sf, not in the data. Details:
<code>docs/known_issues.md</code> KI-18, <code>cost_comparisons/wod_flags/README.md</code>.</p>

<h3 id="n-open">3. Open decisions</h3>
<ul>
<li><strong>KI-21, XBT depth cap of 2900&nbsp;m:</strong> decided 2026-10-27; <em>team approval pending.</em></li>
<li><strong>KI-19, WOD flags beyond a cast&rsquo;s standard levels</strong>
(<code>chain.wod_flags_extend_levels</code>): 0&nbsp;=&nbsp;never extend; 1&nbsp;=&nbsp;always;
2&nbsp;=&nbsp;only when the last two levels agree (current default, affects at most 0.09% of values).
<em>Sign-off on option&nbsp;2 pending.</em></li>
</ul>

<h3 id="n-err">4. Errata and known limitations</h3>
<ul>
<li><strong>Decision (2026-10-29): the analyses use each obs class&rsquo;s own bin means for the split.</strong>
Analysis&nbsp;03 shows the split&rsquo;s two terms, anomaly and mean, as the team asked; with each class&rsquo;s own
bin means both terms stay per class, which fits the specification&rsquo;s per-class rule.
<code>cost_profiles.F</code> instead pools the bin means over all obs classes; that version is kept as
analysis&nbsp;14 (anomaly term) and under Metadata (mean term, all classes together).
<em>To switch the analyses to the Fortran (pooled) version:</em> <code>ecco-insitu profile-analyze --split pooled</code>
(or <code>CORE_SPLIT = 'pooled'</code> in <code>diagnostics/profile_analyses/compute.py</code>), then
<code>profile-report</code>; a replot is enough, no recomputing. With pooled means the per-class mean-term line
is left out of analysis&nbsp;03. See also HANDOFF.md.</li>
<li><strong>The pooled (Fortran) split</strong> (since 2026-10-28; the main version until 2026-10-29, now
analysis&nbsp;14) removes one mean per (geodesic bin, depth) over all obs classes pooled, as ECCO
v4r6&rsquo;s <code>cost_profiles.F</code>, with the mean term under Metadata. Checked: for run 20261027 (all seven obs classes, vs V4r6), the
anomaly cost summed over classes, its data count, the mean term and its number of terms all equal
<code>ecco-insitu model-cost</code>&rsquo;s on the same files (T: 2.87925&times;10&#8311; over 245,226,456 data;
mean term 1.96488&times;10&#8309; over 589,586 terms). <code>model-cost</code> reproduces the team&rsquo;s v4r6 cost
bars; neither is yet checked against a model run&rsquo;s own cost output. Because the pooled mean depends on
which classes are included, a report made with <code>--sources</code> has a different pooled split.</li>
<li><strong>Decision (2026-10-29): depth bands for the map images of analyses 09 and 10</strong>, not all 97
levels: 0&ndash;50, 50&ndash;100, 100&ndash;250, 250&ndash;500, 500&ndash;1000, 1000&ndash;2000, 2000&ndash;4000&nbsp;m and deeper,
plus all depths (<code>MAP_DEPTH_BANDS</code> in <code>compute.py</code>; changing them needs a re-analysis).
<strong>Since 2026-10-30 the Cost map explorer</strong> (top right) draws the maps in the browser for any single level,
100&nbsp;m band, 15 or 30 groups of levels, flagged cost spikes, 5-year period, and cost part, from the saved
per-bin data, so the images only cover the standard bands.</li>
<li><strong>Cost map explorer: flagged spikes.</strong> A level is flagged when its mean cost per datum (<code>true</code>
weights, total misfit or ECCO anomaly term, levels with at least 30 data) is above 0.5 and at least 1.4 times the median of the
levels 300&ndash;1000&nbsp;m above and below it. Broad bumps are flagged at each of their levels. These thresholds are
our choice (<code>_spikes</code> in <code>diagnostics/profile_analyses/viewer.py</code>).</li>
<li><strong>Cost map explorer: the mean-bias diagnostic</strong> (since 2026-10-31). The signed misfit, observation minus
reference, averaged per bin over any depths and years, in &deg;C or psu. It is <em>not</em> part of any cost, and is kept
in its own row. Why: ECCO&rsquo;s mean term uses the offset over the whole assimilation period (that is the window the
state estimate is fit over), so a per-period mean term would not be ECCO&rsquo;s; but a time-resolved offset shows drift
(e.g. Argo&rsquo;s North Atlantic 2200&nbsp;m offset against the model grows after 2020; see Data notes). Checked: over all
years it reproduces the saved per-bin bias to 1&times;10<sup>&minus;6</sup>&nbsp;&deg;C.</li>
<li><strong>Cost map explorer: precision.</strong> Values are stored to 3 significant digits (16-bit floats); values below
about 6&times;10<sup>&minus;5</sup> lose precision, but they are zero on every color scale. Checked: the explorer&rsquo;s
data reproduce analysis&nbsp;03 at the levels tested.</li>
<li><strong>In situ data viewer</strong> (top right, since 2026-11-02): the observations themselves, not costs. A web
copy of the team&rsquo;s original geodesic-binning app: T and S anomalies (observation minus climatology) per
geodesic bin, at any depth level and any range of years; zoomed in, one cell per profile with its true location.
Only values the chain kept (weight&nbsp;&gt;&nbsp;0). Checked: its bin counts, means and standard deviations
reproduce a direct computation from the yearly files (GLD 2017, level 1). It opens on the class shown here, and
its &larr;&nbsp;report button comes back; its own Guide lists every difference from the original app.</li>
<li><strong>Two small differences from <code>model-cost</code>:</strong> profiles without a geodesic bin (about
14,000 of 441 million weighted values in run 20261027_142247) have no split cost here; and data whose
climatology is missing are left out of all costs here, while ECCO keeps them in the model cost
(none in these runs).</li>
<li><strong>Split vs climatology</strong> is our extension; ECCO splits only the model&ndash;data cost.</li>
<li><strong>Analysis 08:</strong> the specification asks for total cost through time &ldquo;after all factors
removed&rdquo;; that is the <code>true</code> line. The <code>final</code> and <code>nosf</code> lines are
shown too.</li>
<li><strong>The model costs are approximate:</strong> V<sub>estim</sub> comes from monthly means, so sub-monthly
variability shows up as misfit; profiles after December 2025 have no model value.</li>
<li><strong>Corrections to earlier versions of this report</strong> (before 2026-10-28):
the depth note said levels with fewer than 30 observations were hidden (only levels with none are);
the histogram text said 2 means 100&sigma; (it means 10&sigma;); the WOD-flags note said a flag of 1 means
good (0 means accepted) and listed Argo and MEOP among the WOD classes (they aren&rsquo;t);
the split was described as mirroring <code>cost_profiles.F</code> (until 2026-10-28 it used each obs
class&rsquo;s own mean, now <code>split_own</code>, and left out the mean term); and the map bins with no data were drawn as zero cost (now blank).</li>
<li><strong>Analysis 02 changed on 2026-10-28.</strong> It used to average only the data that had a reference
value for the selected cost type (the same data as the costs), so it differed between the cost-type tabs:
under vs V4r6 it left out every datum with no model value. Measured on run 20261027_142247:
CTD 14% fewer data under vs V4r6 (mean T differed by up to 0.64&nbsp;&deg;C, at 40&nbsp;m), gliders 4% (0.13&nbsp;&deg;C),
XBT 3% (0.17&nbsp;&deg;C, at 2200&nbsp;m), Argo 1% (0.02&nbsp;&deg;C). It now averages every observation with
weight&nbsp;&gt;&nbsp;0 and is the same in every tab. The old version shows the observations behind each cost
type&rsquo;s costs, so it may be worth having again. <em>To revert:</em> in
<code>diagnostics/profile_analyses/compute.py</code>, <code>_accumulate_file</code>, accumulate the
<code>a02_*</code> sums with the cost mask <code>ok</code> instead of <code>obs</code>, and drop analysis&nbsp;02 from
<code>NO_COST</code> in <code>report.py</code>.</li>
</ul>
{_split_comparison_html(metas)}
{_year_split_html(metas)}
"""

# ── CSS ────────────────────────────────────────────────────────────────────────

_CSS_FLAT = """
body { font-family: sans-serif; margin: 2em; color: #222; }
h1   { border-bottom: 2px solid #aaa; padding-bottom: 0.3em; }
h2   { border-bottom: 1px solid #ddd; margin-top: 2em; }
h3   { color: #444; margin-top: 1.5em; }
h4   { color: #666; font-weight: normal; margin-top: 1em; }
table { border-collapse: collapse; margin: 1em 0; }
th, td { border: 1px solid #ccc; padding: 4px 10px; text-align: left; }
th { background: #f0f0f0; }
figure { margin: 1em 0; }
figure img { max-width: 100%; border: 1px solid #eee; }
figcaption { font-size: 0.85em; color: #555; margin-top: 0.3em; }
.section-header { background: #f8f8f8; padding: 0.5em 1em; border-left: 4px solid #888; }
.glossary { background: #fafafa; border: 1px solid #ddd; padding: 1em 1.5em; margin: 1.5em 0; }
.glossary h2 { border: none; margin-top: 0; font-size: 1.1em; }
.glossary table { font-size: 0.9em; }
code { background: #f0f0f0; padding: 1px 4px; border-radius: 3px; font-size: 0.9em; }
.issues { border: 1px solid #f0c080; background: #fffdf5; padding: 1em 1.5em; margin: 2em 0; }
.issues h2 { border: none; margin-top: 0; color: #7a5000; }
.issues h3 { color: #7a5000; margin-top: 1.2em; }
.issues .decision { font-weight: bold; color: #a04000; }
"""

_CSS_INTERACTIVE = """
:root { --accent: #1a5ca8; --accent-light: #e8f0fb; --border: #d0d0d0; }
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  display: flex; flex-direction: column; height: 100vh; overflow: hidden; color: #222;
  font-size: 14px;
}
/* ── header ── */
#header {
  padding: 0.5em 1em; background: #fff; border-bottom: 2px solid var(--border);
  display: flex; align-items: center; gap: 0.8em; min-height: 2.4em; flex-shrink: 0;
}
#header h1 { font-size: 1.05em; font-weight: 600; }
/* ── tab rows ── */
#nav { background: #f7f7f7; border-bottom: 1px solid var(--border); flex-shrink: 0; }
.tab-row {
  display: flex; align-items: center; gap: 0.3em; padding: 0.35em 1em; flex-wrap: wrap;
  border-bottom: 1px solid #eee;
}
.tab-row:last-child { border-bottom: none; }
.row-label {
  font-size: 0.78em; color: #888; text-transform: uppercase; letter-spacing: 0.04em;
  min-width: 6em; flex-shrink: 0;
}
.tab {
  padding: 0.28em 0.7em; border: 1px solid var(--border); border-radius: 4px;
  cursor: pointer; background: white; font-size: 0.88em; user-select: none;
  transition: background 0.1s, color 0.1s;
}
.tab:hover:not(.active):not([disabled]) { background: var(--accent-light); border-color: var(--accent); }
.tab.active { background: var(--accent); color: white; border-color: var(--accent); }
.tab[disabled] { opacity: 0.3; cursor: default; }
.tab.na { opacity: 0.35; pointer-events: none; }
.excl-line { background: #fdecea; border-left: 4px solid #c0392b; padding: 0.3em 0.7em; margin: 0 0 0.6em; font-size: 0.85em; color: #4a1410; }
.excl-note { background: #fdecea; border: 2px solid #c0392b; border-left-width: 6px; border-radius: 4px; padding: 0.6em 0.9em;
  margin: 0.6em 0 1em; line-height: 1.5; color: #4a1410; font-size: 0.95em; }
.tab.cmp-tab { border-color: #6c3483; color: #6c3483; margin-left: 0.8em; }
.tab.cmp-tab.active { background: #6c3483; color: #fff; }
#foldbar { display: flex; align-items: center; gap: 0.8em; padding: 0.2em 1em; font-size: 0.85em; }
#foldbar .tab { font-size: 0.8em; padding: 0.1em 0.5em; }
#foldsum { color: #555; display: none; }
#nav.folded #navrows { display: none; }
#nav.folded #foldsum { display: inline; }
/* the analysis buttons' short names, slanted up and to the right like a plot's tick labels */
#an-row { padding-top: 3.6em; }
.an-group { display: inline-flex; flex-direction: column; align-items: flex-start; gap: 0.25em; padding: 0 0.6em;
  border-left: 1px solid #ddd; }
.an-group:first-of-type { border-left: none; padding-left: 0; }
.an-btns { display: flex; gap: 0.3em; }
.an-group-name { white-space: nowrap; font-size: 0.7em; color: #889; text-transform: uppercase; letter-spacing: 0.03em; }
.an-wrap { position: relative; display: inline-block; }
.an-name { position: absolute; left: 55%; bottom: 100%; margin-bottom: 0.2em; transform-origin: 0 100%;
  transform: rotate(-28deg); white-space: nowrap; font-size: 0.74em; color: #567; pointer-events: none; }
.an-wrap:has(.an-tab.active) .an-name { color: var(--accent); font-weight: 600; }
img.zoomable { cursor: zoom-in; }
#zoom { position: fixed; inset: 0; background: rgba(255,255,255,0.97); z-index: 50; overflow: auto;
        display: flex; align-items: flex-start; justify-content: center; cursor: zoom-out; padding: 1em; }
#zoom[hidden] { display: none; }
#zoom img { width: 100%; height: auto; max-width: none; border: none; }
.zoom-hint { position: fixed; top: 0.5em; right: 1em; font-size: 0.8em; color: #888; }
.row-note { font-size: 0.8em; color: #888; margin-left: 0.6em; font-style: italic; }
/* ── main split ── */
#main { display: flex; flex: 1; overflow: hidden; }
/* figure area */
#fig-area { flex: 1; overflow-y: auto; padding: 1em 1.5em; }
.panel { display: none; }
.panel.active { display: block; }
figure { margin-bottom: 1em; }
figure img { max-width: 100%; border: 1px solid #eee; border-radius: 2px; display: block; }
figcaption { font-size: 0.78em; color: #888; margin-top: 0.3em; }
/* side panel */
#side {
  width: 280px; min-width: 200px; max-width: 340px;
  overflow-y: auto; padding: 1em; border-left: 1px solid var(--border);
  background: #fafafa; flex-shrink: 0; font-size: 0.88em;
}
#side h3 { font-size: 0.95em; color: #111; margin-bottom: 0.5em; line-height: 1.3; }
#desc-body { line-height: 1.5; color: #444; }
#desc-body code { background: #eee; padding: 1px 3px; border-radius: 2px; font-size: 0.9em; }
details { margin-top: 1em; }
details summary {
  cursor: pointer; font-size: 0.82em; color: #888; user-select: none;
  padding: 0.2em 0; border-top: 1px solid #e8e8e8; list-style: none;
}
details summary::before { content: '▶ '; font-size: 0.7em; }
details[open] summary::before { content: '▼ '; }
details > div { padding-top: 0.5em; }
/* inside details */
.gloss-table { border-collapse: collapse; font-size: 0.85em; margin: 0.5em 0; width: 100%; }
.gloss-table th, .gloss-table td { border: 1px solid #ddd; padding: 3px 6px; text-align: left; }
.gloss-table th { background: #f0f0f0; }
code { background: #f0f0f0; padding: 1px 3px; border-radius: 2px; font-size: 0.9em; }
.meta-table { border-collapse: collapse; font-size: 0.82em; width: 100%; margin: 0.4em 0; }
.meta-table th, .meta-table td { border: 1px solid #ddd; padding: 3px 6px; }
.meta-table th { background: #f0f0f0; width: 7em; }
/* header right-side links */
.hdr-link { font-size: 0.82em; color: var(--accent); cursor: pointer; white-space: nowrap; }
.hdr-link:hover { text-decoration: underline; }
.hdr-right { margin-left: auto; display: flex; align-items: center; gap: 0.5em; }
.hdr-notes { color: #555; margin-right: 0.2em; text-decoration: none; padding: 0.3em 0.6em; border: 1px solid #ccc; border-radius: 5px; }
.hdr-notes:hover { background: #f3f3f3; text-decoration: none; }
.explorer-btn { background: var(--accent); color: #fff; text-decoration: none;
  font-size: 0.9em; font-weight: 600; padding: 0.35em 0.9em; border-radius: 5px; white-space: nowrap;
  box-shadow: 0 1px 3px rgba(0,0,0,0.2); }
.explorer-btn:hover { background: #134a8a; }
.map-hint { background: #eef4fc; border: 1px solid #c5d9f1; border-radius: 4px; padding: 0.4em 0.7em;
  margin-bottom: 0.7em; font-size: 0.86em; color: #234; }
.map-hint a { color: var(--accent); font-weight: 600; }
#notes-page { flex: 1; overflow-y: auto; background: #fff; }
.notes-inner { max-width: 52em; margin: 0 auto; padding: 1.2em 1.5em 3em; line-height: 1.55; color: #333; }
.notes-inner h2 { font-size: 1.25em; margin: 0.6em 0 0.3em; }
.notes-inner h3 { font-size: 1.02em; margin: 1.3em 0 0.4em; color: #111; }
.notes-inner p, .notes-inner li { margin: 0.4em 0; }
.notes-inner ul { padding-left: 1.3em; }
.notes-lede { color: #777; font-style: italic; }
.notes-toc { font-size: 0.9em; background: #f6f7f9; border: 1px solid #e3e5e8; border-radius: 4px; padding: 0.4em 0.7em; }
.notes-toc a, .notes-lede a { color: var(--accent); }
.notes-table { width: auto; font-size: 0.88em; }
.notes-table td:nth-child(n+4) { text-align: right; font-variant-numeric: tabular-nums; }
"""


# ── utility functions ──────────────────────────────────────────────────────────

def _make_site(html, out_dir):
    """Copy figures to out_dir/figures/ and rewrite src to relative paths.

    Produces a directory that can be served as a static site (GitHub Pages,
    any HTTP host) without base64 bloat.  Output filename: index.html.
    """
    fig_dir = Path(out_dir) / 'figures'
    fig_dir.mkdir(exist_ok=True)

    def _replace(m):
        path = Path(m.group(1))
        # derive a flat descriptive name from the path structure:
        # .../CTD_WOD/figures/vs_clim/02_mean_T_S_depth.png
        #  -> CTD_WOD_vs_clim_01_mean_T_S_depth.png
        parts = path.parts
        try:
            fig_idx = next(i for i, p in enumerate(parts) if p == 'figures')
            source = parts[fig_idx - 1] if fig_idx > 0 else ''
            # cost_type is one dir below 'figures', stem one below that
            inner = parts[fig_idx + 1:-1]   # dirs between 'figures' and filename
            name_parts = [p for p in [source] + list(inner) + [path.stem] if p]
            new_name = '_'.join(name_parts) + path.suffix
        except (StopIteration, IndexError):
            new_name = path.name
        dest = fig_dir / new_name
        try:
            shutil.copy2(path, dest)
        except OSError:
            return m.group(0)
        # version tag from the file's contents: a changed figure gets a new URL, so browsers don't show
        # a cached old copy
        tag = hashlib.sha1(dest.read_bytes()).hexdigest()[:10]
        return f'src="figures/{new_name}?v={tag}"'

    return re.sub(r'src="file://([^"]+)"', _replace, html)


def _embed_images(html):
    """Replace file:// image src attributes with inline base64 data URIs."""
    def _replace(m):
        path = m.group(1)
        try:
            data = Path(path).read_bytes()
            mime = mimetypes.guess_type(path)[0] or 'image/png'
            b64 = base64.b64encode(data).decode()
            return f'src="data:{mime};base64,{b64}"'
        except OSError:
            return m.group(0)
    return re.sub(r'src="file://([^"]+)"', _replace, html)


def _scan_figures(fig_dir):
    """Collect figure paths grouped by analysis number."""
    if not Path(fig_dir).is_dir():
        return {}
    groups = {}
    # T before S within an analysis (the file names would otherwise sort S first)
    def order(p):
        return (p.stem.replace('_T_', '_0_').replace('_S_', '_1_'), p.name)
    for p in sorted(Path(fig_dir).glob('*.png'), key=order):
        m = re.match(r'^(\d+)_', p.stem)
        if not m:
            continue
        num = f'{int(m.group(1)):02d}'
        groups.setdefault(num, []).append(p)
    return groups


def _map_band_labels(metas):
    """{'0': '0–50 m', ...}: depth-band labels from the run's analysis files."""
    for _, meta in metas:
        for f in sorted(Path(meta.get('out', '')).glob('*/analysis_*.nc'))[:1]:
            with netCDF4.Dataset(f) as nc:
                if 'map_band_label' in nc.variables:
                    return {str(i): str(x) for i, x in enumerate(nc['map_band_label'][:])}
    return {}


def _mean_term_table(mt):
    rows = ''.join(
        f'<tr><td>{_html.escape(ct)}</td>'
        + ''.join(f'<td>{d[V]["cost"]:.4e} ({d[V]["count"]:,})</td>' if V in d else '<td></td>' for V in ('T', 'S'))
        + '</tr>' for ct, d in mt.items())
    return ('<table class="gloss-table"><tr><th>cost type</th><th>T (terms)</th><th>S (terms)</th></tr>'
            + rows + '</table>')


def _meta_table(meta, css_class='meta-table'):
    rows = []
    for k, v in meta.items():
        if k == 'ecco_mean_term':
            rows.append(f'<tr><th>ECCO mean term (all obs classes)</th><td>{_mean_term_table(v)}</td></tr>')
            continue
        rows.append(
            f'<tr><th>{_html.escape(str(k))}</th>'
            f'<td>{_html.escape(str(v))}</td></tr>'
        )
    return f'<table class="{css_class}">' + ''.join(rows) + '</table>'


def _collect_data(input_dirs):
    """
    Returns:
        data  : dict[source][cost_type][analysis_num] = [(abs_path_str, caption), ...]
        metas : list of (input_name, meta_dict)
    """
    data = {}
    metas = []

    for inp in input_dirs:
        inp = Path(inp)
        meta_path = inp / 'meta.json'
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        metas.append((inp.name, meta))

        sources = sorted(
            s.name for s in inp.iterdir()
            if s.is_dir() and not s.name.startswith('.')
        )
        for source in sources:
            src_dir = inp / source / 'figures'
            if not src_dir.is_dir():
                continue
            subdirs = [d for d in src_dir.iterdir() if d.is_dir()]
            if subdirs:
                fig_roots = [(sd.name, sd) for sd in sorted(subdirs)]
            else:
                fig_roots = [('', src_dir)]

            for cost_type, fig_dir in fig_roots:
                ct_key = cost_type or '_default'
                groups = _scan_figures(fig_dir)
                for num, paths in groups.items():
                    atitle = _ANALYSIS_TITLES.get(num, f'Analysis {num}')
                    entries = []
                    for fpath in paths:
                        cap = f'{source} — {atitle}'
                        if cost_type:
                            cap += f' ({cost_type})'
                        cap += f'  [{fpath.stem}]'
                        entries.append((str(fpath.resolve()), cap))
                    data.setdefault(source, {}).setdefault(ct_key, {})[num] = entries

    return data, metas


# ── interactive HTML ───────────────────────────────────────────────────────────

def _ct_label(ct):
    """A cost-type tab's text: vs_clim -> 'vs climatology', vs_V5r1 -> 'vs V5r1', compare_V4r6_V5r1 -> 'compare V4r6 and V5r1'."""
    if ct == 'vs_clim':
        return 'vs climatology'
    if ct.startswith('compare_'):
        a, b = ct[8:].split('_', 1)
        return f'compare {a} and {b}'
    return 'vs ' + ct[3:] if ct.startswith('vs_') else ct


def _ct_title(ct):
    if ct == 'vs_clim':
        return 'Costs against the WOA23 climatology'
    if ct.startswith('compare_'):
        a, b = ct[8:].split('_', 1)
        return (f'{a} and {b} side by side: line plots show both models (blue {a}, orange {b}); maps show {b} − {a} '
                f'(red: {b} fits worse). Only the analyses where a comparison makes sense. Each model\'s lines use the data '
                f'that have a value from that model, so the two sides can cover slightly different data '
                f'(e.g. {a} has no value in some places {b} has).')
    return f'Costs against the {ct[3:]} model (its monthly means at each profile)'


def _build_interactive_html(data, metas, title, bin_viewer=None):
    from ecco_insitu.diagnostics.profile_analyses import nav
    sources = sorted(data.keys())
    # cost types in reading order: the climatology, the models (as named in profile-analyze), the comparisons
    _cts = {ct for src in data.values() for ct in src.keys()}
    all_cost_types = sorted(_cts, key=lambda ct: (0 if ct == 'vs_clim' else 2 if ct.startswith('compare_') else 1, ct))
    all_analyses = sorted({
        an for src in data.values() for ct in src.values() for an in ct.keys()
    })

    # panels: one per (source, cost type, analysis, depth band); band 'all' unless the file name has __z<N>
    def band_of(path):
        """Panel key from the file name: cost part (__anomaly / __mean) and depth band (__z<N>)."""
        stem = Path(path).stem
        z = re.search(r'__z(\d+)$', stem)
        part = re.search(r'__(anomaly|mean)(__z\d+)?$', stem)
        key = (f'-{part.group(1)}' if part else '') + (f'-z{z.group(1)}' if z else '')
        return key or 'all'
    panels = []
    bands_seen = set()
    for source in sources:
        for cost_type in all_cost_types:
            for an in all_analyses:
                entries = data.get(source, {}).get(cost_type, {}).get(an, [])
                if not entries:
                    continue
                by_band = {}
                for path, cap in entries:
                    by_band.setdefault(band_of(path), []).append((path, cap))
                for band, ents in by_band.items():
                    z = re.search(r'-z(\d+)$', band)
                    if z:
                        bands_seen.add(z.group(1))
                    pid = f'p-{source}-{cost_type}-{an}' + ('' if band == 'all' else band)
                    figs_html = ''.join(
                        f'<figure>'
                        f'<img src="file://{_html.escape(path)}" alt="" loading="lazy" class="zoomable">'
                        f'<figcaption>{_html.escape(cap)}</figcaption>'
                        f'</figure>'
                        for path, cap in ents
                    )
                    panels.append(f'<div class="panel" id="{_html.escape(pid)}">{figs_html}</div>')
    part_tabs = ''.join(f'<button class="tab part-tab" data-part="{p}">{lab}</button>' for p, lab in
                        (('mean', 'ECCO mean term'), ('anomaly', 'ECCO anomaly term'), ('unsplit', 'total misfit (not in ECCO)')))
    band_labels = _map_band_labels(metas)
    band_tabs = '<button class="tab band-tab" data-band="all">all depths</button>' + ''.join(
        f'<button class="tab band-tab" data-band="{b}">{_html.escape(band_labels.get(b, "band " + b))}</button>'
        for b in sorted(bands_seen, key=int))

    # metadata for side panel — with a note when estim_dir is set
    meta_sections = ''
    for inp_name, meta in metas:
        meta_sections += (
            f'<p style="font-weight:600;margin-bottom:0.3em">'
            f'{_html.escape(inp_name)}</p>'
        )
        if meta:
            meta_sections += _meta_table(meta)
        estim = (meta.get('estim_dir') or meta.get('models')) if meta else None
        if estim and estim != 'None':
            meta_sections += (
                '<p style="margin-top:0.5em;padding:0.4em 0.6em;'
                'background:#fff8e8;border:1px solid #e8d080;border-radius:3px;'
                'font-size:0.85em;line-height:1.4">'
                '<strong>Note on the model costs:</strong> V<sub>estim</sub> was computed '
                'from each model&rsquo;s <strong>monthly-mean</strong> THETA/SALT fields '
                '(not exact model state). Sub-monthly variability is not captured; '
                'treat the model costs as approximate.'
                '</p>'
            )

    # pass descriptions to JS as JSON
    desc_data = {
        num: [_ANALYSIS_TITLES.get(num, ''), _ANALYSIS_DESC.get(num, '')]
        for num in all_analyses
    }

    # which (source|cost_type|analysis) combos exist
    exists = {
        f'{src}|{ct}|{an}': True
        for src in data
        for ct in data[src]
        for an in data[src][ct]
        if data[src][ct][an]
    }

    # tab buttons — no inline onclick; event listeners wired in JS
    src_tabs = ''.join(
        f'<button class="tab src-tab" data-src="{_html.escape(s)}">{_html.escape(s)}</button>'
        for s in sources
    )
    cost_tabs = ''.join(
        f'<button class="tab cost-tab{" cmp-tab" if ct.startswith("compare_") else ""}" data-ct="{_html.escape(ct)}" '
        f'title="{_html.escape(_ct_title(ct))}">{_html.escape(_ct_label(ct))}</button>'
        for ct in all_cost_types
    )
    def _an_tab(an):
        short = _ANALYSIS_SHORT.get(an, '')
        return (f'<span class="an-wrap"><span class="an-name" aria-hidden="true">{_html.escape(short)}</span>'
                f'<button class="tab an-tab" data-an="{an}"'
                f' title="{_html.escape(_ANALYSIS_TITLES.get(an, an))}">{an}</button></span>')
    # one group of buttons per ANALYSIS_GROUPS entry, its name below; analyses in no group go last
    grouped = [(g, [an for an in ans if an in all_analyses]) for g, ans in ANALYSIS_GROUPS]
    rest = [an for an in all_analyses if not any(an in ans for _, ans in grouped)]
    an_tabs = ''.join(
        f'<span class="an-group"><span class="an-btns">{"".join(_an_tab(an) for an in ans)}</span>'
        f'<span class="an-group-name">{_html.escape(g)}</span></span>'
        for g, ans in grouped + ([('', rest)] if rest else []) if ans)

    js = f"""
const SOURCES = {json.dumps(sources)};
const COST_TYPES = {json.dumps(all_cost_types)};
const ANALYSES = {json.dumps(all_analyses)};
const DESCS = {json.dumps(desc_data)};
const EXISTS = {json.dumps(exists)};
const NO_COST = ['02', '01'];   // observations only: the same for every cost type
const BAND_ANALYSES = ['09', '10'];
const PART_ANALYSES = ['10', '11'];

let curSource = SOURCES[0], curCost = COST_TYPES.find(c => c !== 'vs_clim' && !c.startsWith('compare_')) || COST_TYPES[0],   // default: the (first) model
    curAn = null, curBand = 'all', curPart = 'unsplit';
let HAS_EXPLORER = false;
const BIN_VIEWER_URL = {json.dumps(bin_viewer or '')};

function exists(src, ct, an) {{
  return !!EXISTS[src + '|' + ct + '|' + an];
}}

function firstExisting(src, ct) {{
  for (const an of ANALYSES) if (exists(src, ct, an)) return an;
  return null;
}}

function availableCosts(src) {{
  return COST_TYPES.filter(ct => ANALYSES.some(an => exists(src, ct, an)));
}}

var render = function () {{
  // source tabs
  document.querySelectorAll('.src-tab').forEach(t =>
    t.classList.toggle('active', t.dataset.src === curSource)
  );
  // cost-type tabs — hide unavailable ones; greyed for analyses that involve no cost
  const avail = availableCosts(curSource);
  const noCost = NO_COST.includes(curAn);
  document.querySelectorAll('.cost-tab').forEach(t => {{
    const show = avail.includes(t.dataset.ct);
    t.style.display = show ? '' : 'none';
    t.classList.toggle('active', t.dataset.ct === curCost && !noCost);
    t.classList.toggle('na', noCost);
  }});
  document.getElementById('cost-note').textContent =
    noCost ? 'not used: analysis ' + curAn + ' shows observed values only (no cost)'
    : curCost.startsWith('compare_') ? 'the analyses where a comparison makes sense (03, 05, 06, 07, 10, 11); the others are grayed out' : '';
  // analysis tabs
  document.querySelectorAll('.an-tab').forEach(t => {{
    const ok = exists(curSource, curCost, t.dataset.an);
    t.toggleAttribute('disabled', !ok);
    t.classList.toggle('active', t.dataset.an === curAn);
  }});
  // cost-part row (06, 07) and depth-band row (05, 06; per-band maps are the total misfit only)
  const usePart = PART_ANALYSES.includes(curAn);
  document.getElementById('part-row').style.display = usePart ? '' : 'none';
  document.querySelectorAll('.part-tab').forEach(t => t.classList.toggle('active', t.dataset.part === curPart));
  const part = usePart && curPart !== 'unsplit' ? '-' + curPart : '';
  const bandRow = document.getElementById('band-row');
  const useBand = BAND_ANALYSES.includes(curAn) && !part;
  document.getElementById('part-note').textContent = (usePart && part && curAn === '10')
    ? 'all depths only here; other depths, cost parts and periods: Cost map explorer (top right)' : '';
  if (bandRow) bandRow.style.display = useBand ? '' : 'none';
  document.querySelectorAll('.band-tab').forEach(t =>
    t.classList.toggle('active', t.dataset.band === curBand));
  // figure panel
  document.getElementById('map-hint').style.display =
    (HAS_EXPLORER && ['09', '10', '11'].includes(curAn)) ? '' : 'none';
  document.getElementById('map-hint-link').href = 'viewer.html?src=' + encodeURIComponent(curSource) +
    '&ct=' + encodeURIComponent(curCost) + (PART_ANALYSES.includes(curAn) && curPart ? '&part=' + curPart : '');   // the explorer opens on the mean term otherwise
  document.getElementById('peak-hint').style.display = (HAS_EXPLORER && curAn === '03') ? '' : 'none';
  updatePeakLink();
  // both header buttons open on the class shown here
  document.getElementById('map-explorer').href = 'viewer.html?src=' + encodeURIComponent(curSource) +
    '&ct=' + encodeURIComponent(curCost);
  if (BIN_VIEWER && document.getElementById('bin-viewer')) document.getElementById('bin-viewer').href = BIN_VIEWER + '?src=' + encodeURIComponent(curSource) +
    '&back=' + encodeURIComponent(location.href.split('?')[0].split('#')[0]);
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  if (curAn) {{
    const base = 'p-' + curSource + '-' + curCost + '-' + curAn;
    const el = (useBand && curBand !== 'all' && document.getElementById(base + '-z' + curBand))
               || document.getElementById(base + part) || document.getElementById(base);
    if (el) el.classList.add('active');
  }}
  // description side panel
  const d = DESCS[curAn] || ['', ''];
  document.getElementById('desc-title').textContent = d[0];
  document.getElementById('desc-body').innerHTML = d[1];
}};

function selectSource(src) {{
  // keep the cost type and analysis if this source has them
  curSource = src;
  const avail = availableCosts(src);
  if (!avail.includes(curCost)) curCost = avail[0] || COST_TYPES[0];
  if (!exists(curSource, curCost, curAn)) curAn = firstExisting(curSource, curCost);
  render();
}}

function selectCost(ct) {{
  curCost = ct;
  if (!exists(curSource, curCost, curAn)) curAn = firstExisting(curSource, curCost);
  render();
}}

function selectAnalysis(an) {{
  if (!exists(curSource, curCost, an)) return;
  curAn = an;
  render();
}}

// keyboard shortcuts: left/right arrows to cycle sources, up/down for analyses
document.addEventListener('keydown', e => {{
  if (e.target.tagName === 'INPUT' || !notesPage.hidden || !zoom.hidden) return;
  if (e.key === 'ArrowRight') {{
    const i = (SOURCES.indexOf(curSource) + 1) % SOURCES.length;
    selectSource(SOURCES[i]);
  }} else if (e.key === 'ArrowLeft') {{
    const i = (SOURCES.indexOf(curSource) - 1 + SOURCES.length) % SOURCES.length;
    selectSource(SOURCES[i]);
  }} else if (e.key === 'ArrowDown') {{
    const i = ANALYSES.indexOf(curAn);
    for (let j = i + 1; j < ANALYSES.length; j++) {{
      if (exists(curSource, curCost, ANALYSES[j])) {{ selectAnalysis(ANALYSES[j]); break; }}
    }}
  }} else if (e.key === 'ArrowUp') {{
    const i = ANALYSES.indexOf(curAn);
    for (let j = i - 1; j >= 0; j--) {{
      if (exists(curSource, curCost, ANALYSES[j])) {{ selectAnalysis(ANALYSES[j]); break; }}
    }}
  }}
}});

// wire up tab event listeners
document.querySelectorAll('.src-tab').forEach(btn =>
  btn.addEventListener('click', () => selectSource(btn.dataset.src))
);
document.querySelectorAll('.cost-tab').forEach(btn =>
  btn.addEventListener('click', () => selectCost(btn.dataset.ct))
);
document.querySelectorAll('.an-tab').forEach(btn =>
  btn.addEventListener('click', () => selectAnalysis(btn.dataset.an))
);
document.querySelectorAll('.part-tab').forEach(btn =>
  btn.addEventListener('click', () => {{ curPart = btn.dataset.part; render(); }})
);
document.querySelectorAll('.band-tab').forEach(btn =>
  btn.addEventListener('click', () => {{ curBand = btn.dataset.band; render(); }})
);
// click a figure to see it full width; click again (or Esc) to close
const zoom = document.getElementById('zoom');
document.getElementById('fig-area').addEventListener('click', e => {{
  if (e.target.classList.contains('zoomable')) {{
    zoom.querySelector('img').src = e.target.src;
    zoom.hidden = false;
  }}
}});
zoom.addEventListener('click', () => {{ zoom.hidden = true; }});
document.addEventListener('keydown', e => {{ if (e.key === 'Escape') zoom.hidden = true; }});

// header toggle links
// notes & errata page (kept off the main view)
const notesPage = document.getElementById('notes-page');
function showNotes(on) {{
  notesPage.hidden = !on;
  document.getElementById('main').style.display = on ? 'none' : '';
  document.getElementById('nav').style.display = on ? 'none' : '';
  if (on) notesPage.scrollTop = 0;
}}
document.getElementById('toggle-notes').addEventListener('click', () => showNotes(notesPage.hidden));
document.getElementById('close-notes').addEventListener('click', () => showNotes(false));

['side-gloss', 'side-meta'].forEach(id => {{
  const btn = document.getElementById('toggle-' + id);
  if (btn) btn.addEventListener('click', () => {{
    const el = document.getElementById(id);
    el.open = !el.open;
    document.getElementById('side').scrollTop = 0;
  }});
}});

// the in situ data viewer (bin viewer), if the report was built with --bin-viewer
const BIN_VIEWER = BIN_VIEWER_URL;
// analysis 03: the "investigate a peak" link into the explorer
function updatePeakLink() {{
  const g = id => document.getElementById(id).value;
  document.getElementById('peak-link').href = 'viewer.html?src=' + encodeURIComponent(curSource) + '&ct=' + encodeURIComponent(curCost) +
    '&part=' + g('peak-part') + '&V=' + g('peak-v') + '&peak=' + (+g('peak-a')) + '-' + (+g('peak-b'));
}}
['peak-part', 'peak-v', 'peak-a', 'peak-b'].forEach(id => document.getElementById(id).addEventListener('change', updatePeakLink));
// the map explorer link, if this site has one (profile-report --site)
fetch('viewer/index.json', {{method: 'HEAD'}}).then(r => {{
  if (r.ok) {{ HAS_EXPLORER = true; render(); }}
}}).catch(() => {{}});

// the address holds the view (?src=&ct=&an=&band=&part=), so a view can be linked (the questions page does)
{{
  const q = new URLSearchParams(location.search);
  if (q.get('src') && SOURCES.includes(q.get('src'))) curSource = q.get('src');
  if (q.get('ct') && COST_TYPES.includes(q.get('ct'))) curCost = q.get('ct');
  if (q.get('band')) curBand = q.get('band');
  if (q.get('part')) curPart = q.get('part');
  curAn = q.get('an') && exists(curSource, curCost, q.get('an')) ? q.get('an') : firstExisting(curSource, curCost);
}}
const renderInner = render;
render = function () {{ renderInner();
  const q = new URLSearchParams({{src: curSource, ct: curCost}}); if (curAn) q.set('an', curAn);
  if (curBand && curBand !== 'all') q.set('band', curBand); if (curPart && curPart !== 'unsplit') q.set('part', curPart);
  history.replaceState(null, '', location.pathname + '?' + q.toString()); }};
render();
// fold the settings to one line: the choice is remembered in this browser
{{
  const nav = document.getElementById('nav'), btn = document.getElementById('fold');
  const sum = () => {{ document.getElementById('foldsum').textContent = curSource + ' · ' + curCost + ' · analysis ' + curAn +
    (DESCS[curAn] ? ': ' + DESCS[curAn][0] : ''); }};
  const set = f => {{ nav.classList.toggle('folded', f); btn.innerHTML = f ? '&#9660; show settings' : '&#9650; fold settings'; sum();
    try {{ localStorage.setItem('analysesFolded', f ? '1' : ''); }} catch (e) {{}} }};
  btn.addEventListener('click', () => set(!nav.classList.contains('folded')));
  const r0 = render; render = function () {{ r0(); sum(); }};
  try {{ if (localStorage.getItem('analysesFolded')) set(true); }} catch (e) {{}}
}}
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_html.escape(title)}</title>
<style>{_CSS_INTERACTIVE}{nav.CSS}</style>
</head>
<body>
{nav.row('analyses', title, bin_viewer, {'explorer': 'map-explorer', 'data': 'bin-viewer'})}
<div id="header">
  <h1>Analyses</h1>
  <span class="hdr-link" id="toggle-side-gloss">Terminology</span>
  <span style="color:#ccc">|</span>
  <span class="hdr-link" id="toggle-side-meta">Metadata</span>
  <span style="color:#ccc;font-size:0.8em;margin-left:0.5em">← → cycle sources &nbsp; ↑ ↓ cycle analyses</span>
  <span class="hdr-right">
    <span class="hdr-link hdr-notes" id="toggle-notes" title="This run's findings, decisions and corrections">Notes &amp; errata</span>
  </span>
</div>
<div id="nav">
  <div id="foldbar"><button class="tab" id="fold" title="Fold the settings to one line (more room for the figure)">&#9650; fold settings</button>
    <span id="foldsum"></span></div>
  <div id="navrows">
  <div class="tab-row"><span class="row-label">Source</span>{src_tabs}</div>
  <div class="tab-row"><span class="row-label">Cost type</span>{cost_tabs}<span id="cost-note" class="row-note"></span></div>
  <div class="tab-row" id="an-row"><span class="row-label">Analysis</span>{an_tabs}</div>
  <div class="tab-row" id="part-row" style="display:none"><span class="row-label">Cost</span>{part_tabs}<span id="part-note" class="row-note"></span></div>
  <div class="tab-row" id="band-row" style="display:none"><span class="row-label">Depth</span>{band_tabs}</div>
  </div>
</div>
<div id="zoom" hidden><img alt=""><span class="zoom-hint">click or Esc to close</span></div>
<div id="notes-page" hidden>
  <div class="notes-inner">
    <p><span class="hdr-link" id="close-notes">&larr; Back to the analyses</span></p>
    {_notes_html(metas)}
  </div>
</div>
<div id="main">
  <div id="fig-area">
    
    <div class="map-hint" id="map-hint" style="display:none">These are fixed images for the standard depth bands.
      For any depth level or band, any range of years, the split terms, the misfits and &sigma;, open the
      <a href="viewer.html" id="map-hint-link">Cost map explorer &rarr;</a></div>
    <div class="map-hint" id="peak-hint" style="display:none">A peak in these curves? <b>Investigate it:</b> the explorer finds the
      largest value in a depth range, tells whether it is a worse fit at that depth or a different set of places averaged there, and shows where it comes from.
      <select id="peak-part"><option value="mean" selected>ECCO mean term</option><option value="anomaly">ECCO anomaly term</option><option value="unsplit">total misfit</option></select>
      <select id="peak-v"><option>T</option><option>S</option></select>
      from <input id="peak-a" type="number" value="2000" step="100" style="width:5em"> to <input id="peak-b" type="number" value="2600" step="100" style="width:5em"> m
      <a href="viewer.html" id="peak-link">investigate &rarr;</a> <a href="guide.html#attribution" style="font-weight:normal">(how it works)</a></div>
    {''.join(panels)}
  </div>
  <div id="side">
    <h3 id="desc-title"></h3>
    <div id="desc-body" style="margin-top:0.5em"></div>
    <details id="side-gloss" style="margin-top:1.2em">
      <summary>Terminology</summary>
      <div>{_GLOSSARY_HTML}</div>
    </details>
    <details id="side-meta" style="margin-top:0.6em">
      <summary>Run metadata</summary>
      <div style="margin-top:0.5em">{meta_sections}</div>
    </details>
  </div>
</div>
<script>{js}</script>
</body>
</html>
"""


# ── flat HTML (legacy / PDF) ───────────────────────────────────────────────────

def _compile_flat_report(input_dirs, out_dir, title=None):
    """Generate a sequential flat HTML + PDF (for printing)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_dirs = [Path(d) for d in input_dirs]
    if title is None:
        title = 'Profile Analysis: ' + ', '.join(d.name for d in input_dirs)

    sections = []
    metas = []
    for inp in input_dirs:
        meta_path = inp / 'meta.json'
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        metas.append((inp.name, meta))
        sections.append(f'<h2 class="section-header">Input: {_html.escape(inp.name)}</h2>')
        if meta:
            sections.append(_meta_table(meta))
        sources = sorted(
            s.name for s in inp.iterdir()
            if s.is_dir() and not s.name.startswith('.')
        )
        for source in sources:
            sections.append(f'<h2>{_html.escape(source)}</h2>')
            src_dir = inp / source / 'figures'
            if not src_dir.is_dir():
                continue
            subdirs = [d for d in src_dir.iterdir() if d.is_dir()]
            fig_roots = (
                [(sd.name, sd) for sd in sorted(subdirs)] if subdirs
                else [('', src_dir)]
            )
            for cost_type, fig_dir in fig_roots:
                if cost_type:
                    sections.append(f'<h3>Cost type: {_html.escape(cost_type)}</h3>')
                groups = _scan_figures(fig_dir)
                for num in sorted(groups.keys()):
                    atitle = _ANALYSIS_TITLES.get(num, f'Analysis {num}')
                    sections.append(f'<h4>Analysis {num}: {_html.escape(atitle)}</h4>')
                    desc = _ANALYSIS_DESC.get(num)
                    if desc:
                        sections.append(f'<p>{desc}</p>')
                    for fpath in groups[num]:
                        cap = f'{source} — {atitle}'
                        if cost_type:
                            cap += f' ({cost_type})'
                        cap += f'  [{fpath.stem}]'
                        sections.append(
                            f'<figure><img src="file://{fpath.resolve()}" alt="">'
                            f'<figcaption>{_html.escape(cap)}</figcaption></figure>'
                        )

    glos = (
        '<div class="glossary"><h2>Terminology</h2>' + _GLOSSARY_HTML + '</div>'
    )
    iss = (
        '<div class="issues">' + _notes_html(metas) + '</div>'
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{_html.escape(title)}</title>
<style>{_CSS_FLAT}</style>
</head>
<body>
<h1>{_html.escape(title)}</h1>
{glos}
{''.join(sections)}
{iss}
</body>
</html>
"""
    html_path = out_dir / 'report_flat.html'
    html_path.write_text(doc, encoding='utf-8')
    print(f'Flat HTML: {html_path}')

    pdf_path = out_dir / 'report.pdf'
    try:
        subprocess.run(
            [_CHROME, '--headless', '--disable-gpu',
             f'--print-to-pdf={pdf_path}',
             '--print-to-pdf-no-header',
             str(html_path)],
            check=True, capture_output=True, timeout=300,
        )
        print(f'PDF:       {pdf_path}')
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        print(f'PDF generation failed ({exc}); flat HTML is complete.', file=sys.stderr)

    return out_dir


# ── public API ─────────────────────────────────────────────────────────────────

def compile_report(input_dirs, out_dir, title=None, flat=False, portable=False,
                   site=False, bin_viewer=None):
    """Compile profile-analyze/compare figures into a report.

    Parameters
    ----------
    input_dirs : list of str or Path
    out_dir : str or Path
    title : str, optional
    flat : bool
        Generate a sequential flat HTML + PDF instead of the interactive HTML.
    portable : bool
        Embed all images as base64 data URIs → single self-contained file
        (~23 MB for a full 7-source report).  Output: report_portable.html.
    site : bool
        Copy figures to out_dir/figures/ with relative paths and write
        index.html.  The resulting directory is ready for GitHub Pages or
        any static HTTP host.
    bin_viewer : str, optional
        Address of the in situ data viewer (the geodesic bin viewer, ``ecco-insitu bin-viewer``) for this
        run, e.g. ``https://brucelaughlin.github.io/ecco-bin-viewer/run_20261027_142247/``. Adds the
        "In situ data viewer" button; it opens on the class shown in the report.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    input_dirs = [Path(d) for d in input_dirs]

    if flat:
        return _compile_flat_report(input_dirs, out_dir, title)

    if title is None:
        title = 'Profile Analysis — ' + ', '.join(d.name for d in input_dirs)

    data, metas = _collect_data(input_dirs)
    html = _build_interactive_html(data, metas, title, bin_viewer)

    if portable:
        print('Embedding images…', end=' ', flush=True)
        html = _embed_images(html)
        print('done.')
        out_name = 'report_portable.html'
    elif site:
        print('Copying figures for static site…', end=' ', flush=True)
        html = _make_site(html, out_dir)
        print('done.')
        out_name = 'index.html'
    else:
        out_name = 'report.html'

    html_path = out_dir / out_name
    html_path.write_text(html, encoding='utf-8')
    size_mb = html_path.stat().st_size / 1e6
    print(f'HTML: {html_path}  ({size_mb:.1f} MB)')
    if site:
        n_figs = len(list((out_dir / 'figures').glob('*.png')))
        print(f'      + figures/ ({n_figs} PNG files)')
        _write_map_explorer(input_dirs, out_dir, title, bin_viewer)
        from ecco_insitu.diagnostics.profile_analyses import guide
        (out_dir / 'guide.html').write_text(guide.page(title, bin_viewer), encoding='utf-8')
        print('      + guide.html: the user guide (how the pages and the attribution work)')
        from ecco_insitu.diagnostics.profile_analyses import questions
        idx = json.loads((out_dir / 'viewer' / 'index.json').read_text()) if (out_dir / 'viewer' / 'index.json').exists() else {}
        srcs = sorted({k.split('|')[0] for k in idx.get('files', {})}) or sorted({m.get('source', '') for _, m in metas})
        cts = sorted({k.split('|')[1] for k in idx.get('files', {})}) or ['vs_clim']
        (out_dir / 'questions.html').write_text(questions.page(title, srcs, cts, idx.get('depth', []), bin_viewer), encoding='utf-8')
        print('      + questions.html: common questions as links to preset views')
        print(f'      Ready for GitHub Pages (see ecco-insitu publish-reports).')
    return out_dir


def _write_map_explorer(input_dirs, out_dir, title, bin_viewer=None):
    """The interactive map viewer: viewer.html and its data in viewer/ (see viewer.py). One analysis
    folder only; skipped if the analysis has no viewer data (made before 2026-10-30)."""
    from ecco_insitu.diagnostics.profile_analyses import viewer
    if len(input_dirs) != 1:
        print('      (map explorer: skipped, needs exactly one analysis folder)')
        return
    nc = sorted(Path(input_dirs[0]).glob('*/analysis_*.nc'))
    if not nc:
        return
    with netCDF4.Dataset(nc[0]) as ds:
        if 'viewer__T__unsplit__cell' not in ds.variables:
            print('      (map explorer: skipped, the analysis has no viewer data; re-run profile-analyze)')
            return
    vdir = Path(out_dir) / 'viewer'
    if vdir.exists():
        shutil.rmtree(vdir)
    viewer.write(input_dirs[0], vdir, bin_viewer)
    page = (Path(viewer.__file__).with_name('viewer.html')).read_text()
    from ecco_insitu.diagnostics.profile_analyses import nav
    (Path(out_dir) / 'viewer.html').write_text(page.replace('__TITLE__', _html.escape(title))
                                               .replace('__GUIDE__', viewer.GUIDE_HTML)
                                               .replace('__NAVCSS__', nav.CSS)
                                               .replace('__NAV__', nav.row('explorer', title, bin_viewer, {'data': 'nav-data'})))
    size = sum(f.stat().st_size for f in vdir.iterdir()) / 1e6
    print(f'      + viewer.html and viewer/ ({size:.0f} MB): the interactive map explorer')


def cli(argv=None):
    """CLI entry point (``ecco-insitu profile-report``)."""
    p = argparse.ArgumentParser(
        description='Compile profile-analyze and/or profile-compare figures into a report.')
    p.add_argument('--inputs', nargs='+', required=True,
                   help='One or more profile-analyze or profile-compare output directories')
    p.add_argument('--out', required=True, help='Output directory for report.html')
    p.add_argument('--title', default=None, help='Report title (default: auto)')
    p.add_argument('--flat', action='store_true',
                   help='Generate sequential flat HTML + PDF instead of interactive HTML')
    p.add_argument('--portable', action='store_true',
                   help='Embed all images as base64 data URIs — single self-contained '
                        'file (~23 MB); output: report_portable.html')
    p.add_argument('--site', action='store_true',
                   help='Copy figures to <out>/figures/ and write index.html with '
                        'relative paths — ready for GitHub Pages or any static host')
    p.add_argument('--bin-viewer', metavar='URL', default=None,
                   help='address of this run\'s in situ data viewer (ecco-insitu bin-viewer); adds its button')
    a = p.parse_args(argv)
    compile_report(a.inputs, a.out, a.title, flat=a.flat, portable=a.portable,
                   site=a.site, bin_viewer=a.bin_viewer)
