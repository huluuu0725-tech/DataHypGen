"""Operation aliases with explicit function evidence. Each recipe requires every component."""
import re

# Operation, expression, and one or more required functions. Alternatives are
# supplied separately in operations.py. Do not match generic purpose statements.
_RULES = (
    ('queen', r'queen (?:contiguity|adjacency|weights?)', 'libpysal.weights.Queen'),
    ('rook', r'rook (?:contiguity|adjacency|weights?)', 'libpysal.weights.Rook'),
    ('local_peaks', r'local maxima|local peaks?', 'skimage.feature.peak_local_max'),
    ('angular_direction', r'signed angle between|angle between (?:two )?vectors?', 'numpy.arctan2 numpy.dot'),
    ('chi_square', r'chi square(?:d)? (?:test|statistic)|chi2 statistic', 'scipy.stats.chisquare'),
    ('permutation_p', r'permutation (?:based )?p values?|\d+ permutations|permutation significance', 'scipy.stats.permutation_test'),
    ('mixed_linear', r'linear mixed models?|mixed linear models?', 'statsmodels.regression.mixed_linear_model.MixedLM'),
    ('harmonic_fit', r'harmonic (?:decomposition|fitting|model fitting)|fit (?:a )?(?:single |double )?harmonic model', 'numpy.sin numpy.cos numpy.linalg.lstsq'),
    ('decay_fit', r'fit (?:a |an |the )?(?:exponential decay|power law|exponential|double logistic|sigmoid) models?', 'scipy.optimize.curve_fit'),
    ('rmsd', r'rmsd|root mean square deviation', 'sklearn.metrics.mean_squared_error numpy.sqrt'),
    ('dry_spells', r'(?:identify|detect|count) (?:meteorological )?dry spells?', 'xclim.indices.dry_spell_frequency'),
    ('season_start', r'start of (?:the )?growing season|growing season (?:start|onset)', 'xclim.indices.growing_season_start'),
    ('annual_range', r'annual temperature range|annual range of temperature', 'numpy.ptp'),
    ('class_split', r'(?:split|segment|partition) .{0,42} (?:by|into) (?:\w+ ){0,4}(?:classes|strata|zones|intensity|elevation|groups)|assign .{0,46} to (?:a |the )?(?:\w+ ){0,2}stratum', 'pandas.DataFrame.groupby'),
    ('spatial_split', r'exclude (?:\w+ ){0,4}(?:gauges|stations|pixels|cells|observations)|retain (?:only )?(?:\w+ ){0,4}(?:pixels|observations|stations|cells) (?:where|with|having)', 'xarray.DataArray.where'),
    ('extraction', r'extract .{0,36}(?:biomass|tree cover|evapotranspiration|lai|aerosol optical depth|wind components?|humidity|ndsi|precipitation|soil water|dew point|snow depth|soil temperature|solar radiation|water storage|radiance|land surface temperature|brightness temperature|nighttime lights?|nighttime light|thermal bands?|ndvi|topographic covariates)', 'xarray.Dataset.sel'),
    ('gee_catalog', r'gee catalog search', 'ee.data.listAssets'),
    ('gee_access', r'(?:query|search|extract|select|collect) .{0,90}(?:gee|earth engine|ecmwf era5|modis 061|copernicus s[125]|usgs gfeo)|(?:gee|earth engine) query', 'ee.ImageCollection'),
    ('raster_read', r'raster loading|reading rasters?|open geotiffs?', 'rasterio.open'),
    ('raster_expression', r'raster band math|pixel wise arithmetic|band arithmetic', 'ee.Image.expression'),
    ('metadata', r'metadata retrieval|(?:read|inspect|extract) (?:the )?(?:raster |dataset )?metadata', 'xarray.open_dataset'),
    ('difference_map', r'(?:compute|calculate|generate) .{0,28}difference maps?|minus (?:the |predicted )?\w+|compute .{0,30} minus', 'numpy.subtract'),
    ('derivative', r'(?:temporal|time|first|second) derivatives?|differentiate (?:with respect to|along)', 'xarray.DataArray.differentiate'),
    ('curvature', r'(?:topographic|terrain|planform|profile) curvature|curvature .{0,30}(?:dem|srtm)', 'numpy.gradient numpy.power numpy.divide'),
    ('slope_grid', r'(?:derive|calculate|compute) (?:terrain )?slope rasters?', 'numpy.gradient numpy.hypot numpy.arctan'),
    ('sink_fill', r'fill(?:ing)? (?:the )?(?:sinks|depressions)|depression filling', 'pysheds.grid.Grid.fill_depressions'),
    ('hand', r'height above nearest drainage|(?:compute|derive) hand(?: raster)?', 'pysheds.grid.Grid.compute_hand'),
    ('twi', r'(?:calculate|derive|compute|generate) .{0,60}(?:topographic wetness index|twi)|twi derivation', 'pysheds.grid.Grid.accumulation numpy.gradient numpy.hypot numpy.log numpy.divide'),
    ('wet_runs', r'consecutive (?:wet|dry) day counts?|wet spell duration|run length encoding', 'xclim.indices.run_length.rle'),
    ('texture', r'glcm|gr[ae]y level co occurrence matri(?:x|ces)', 'skimage.feature.graycomatrix skimage.feature.graycoprops'),
    ('calendar_mean', r'(?:annual|monthly|daily|seasonal|yearly|long term) means?', 'xarray.DataArray.resample xarray.DataArray.mean'),
    ('average', r'averaged|averages', 'numpy.mean'),
    ('max', r'(?:daily|annual|monthly|seasonal|pixelwise|hourly) (?:maxima|maximum|max)\b', 'numpy.max'),
    ('min', r'(?:daily|annual|monthly|seasonal|pixelwise|hourly) (?:minima|minimum|min)\b', 'numpy.min'),
    ('variation', r'coefficient of variation|inter annual cv|temporal cv', 'scipy.stats.variation'),
    ('lomb_scargle', r'lomb scargle', 'scipy.signal.lombscargle'),
    ('mutual_information', r'(?<!conditional )mutual information', 'sklearn.feature_selection.mutual_info_regression'),
    ('kurtosis', r'(?:compute|calculate|estimate) .{0,40}kurtosis', 'scipy.stats.kurtosis'),
    ('skewness', r'(?:compute|calculate|estimate) .{0,40}skewness', 'scipy.stats.skew'),
    ('sarima', r'sarima|sarimax', 'statsmodels.tsa.statespace.sarimax.SARIMAX'),
    ('feature_concat', r'(?:assemble|concatenate|construct) (?:a |the )?(?:composite |joint |combined |multivariate )?feature (?:vectors?|matrix)|concatenat(?:e|ion) .{0,28}(?:features|bands|vectors)', 'numpy.concatenate'),
    ('group_test', r'grouped statistical comparison|independent sample comparison', 'scipy.stats.ttest_ind'),
    ('distribution_test', r'distribution comparison|compar(?:e|ing) (?:the )?(?:two |empirical )?distributions', 'scipy.stats.ks_2samp'),
    ('calendar_lag', r'(?:calculate|compute|measure) (?:the )?temporal lag|time differences? between|elapsed days between', 'numpy.subtract'),
    ('stratified_sample', r'stratified (?:random )?sampl\w*', 'sklearn.model_selection.StratifiedShuffleSplit'),
    ('random_sample', r'randomly (?:select|sample|draw)|(?:sample|select|draw) (?:\d+ )?random (?:points|locations|pixels|samples)|simple random sampling', 'numpy.random.Generator.choice'),
    ('shuffle', r'shuffl(?:e|ing) (?:\w+ ){0,3}(?:labels|values|order|pixels)|random permutations?', 'numpy.random.Generator.permutation'),
    ('group_by', r'stratif(?:y|ying|ication|ied analysis|ied by)|group (?:\w+ ){0,3}(?:by|into)|分层分析|按.{1,10}分组', 'xarray.DataArray.groupby'),
    ('binning', r'(?:bin|split|partition|divide|categorize) .{0,50}into .{0,26}(?:bins|classes|intervals|bands)|binning|分箱', 'pandas.cut'),
    ('quantile_bin', r'quartiles?|deciles?|quintiles?|tertiles?|分位分箱', 'pandas.qcut'),
    ('subset', r'(?:select|subsetting|extract|isolate|slice|sample) (?:[^.;]{0,70} )?(?:pixels?|bands?|variables?|observations?|records?|rasters?|channels?|time ?series|timestamps?|subsets?|data|layers?|values?|imagery|images|scenes|stations?|subregions?|grid cells?)|(?:band|variable|pixel|data|time series|raster) (?:selection|extraction|subsetting)|(?:extract|select) (?:monthly |daily |hourly )?(?:precipitation|temperature|elevation|soil moisture|rainfall|lst|aod|ndwi|snow cover|wind speed)|extract .{0,46}(?:reflectance|lst|swc|aod|covariates|land cover|tair|perimeters|soil moisture|precipitation|backscatter|burned area product|temperature|meteorological series)|波段提取|提取波段|按时间切片', 'xarray.Dataset.sel'),
    ('conditional_filter', r'(?:filter(?:ing)?(?: out)?|exclude|discard|retain only|remove|screen) (?:[^.;]{0,60} )?(?:pixels?|values?|observations?|records?|retrievals?|scenes?|images?|rows?|data|outliers?|samples?|flags?|clouds?|qa|qc)|(?:qa|qc|quality|cloud|purity|outlier|flag|quality control) (?:based )?(?:filter\w*|screening)|按条件筛选|质量筛选', 'xarray.DataArray.where'),
    ('grid_alignment', r'(?:spatial|grid|raster) (?:alignment|harmoni[zs]ation)|(?:align|harmoni[sz]e|warp) .{0,80}(?:grids?|rasters?|projection|resolution)|regrid\w*|对齐栅格|栅格对齐', 'rasterio.warp.reproject'),
    ('time_alignment', r'(?:temporal|time series|timestamp|time|calendar|date) (?:align\w*|harmoni[sz]\w*|synchroni[sz]\w*|match\w*)|(?:align|synchroni[sz]e|harmoni[sz]e) .{0,64}(?:time series|temporally|timestamps?|dates?|temporal resolution|time steps?)|时间对齐', 'xarray.align'),
    ('nearest_time', r'nearest (?:available )?(?:time|timestamp|date)|asof join', 'pandas.merge_asof'),
    ('mosaic', r'mosaic(?:king|ked|ing)? (?:\w+ ){0,3}(?:scenes|tiles|rasters|images)|(?:tile|raster|image) mosaicking', 'rasterio.merge.merge'),
    ('overlay', r'overlay (?:with|the|each|on|land|burn|all|point|polygon)|(?:spatial|polygon|vector|geospatial) overlay|叠置分析', 'geopandas.overlay'),
    ('intersection', r'(?:(?:spatial|geometry|geometric|polygon) intersection|intersect (?:\w+ ){0,4}(?:polygons?|boundaries|footprints|geometries|regions|zones|shapes|basins))', 'shapely.intersection'),
    ('polygon_area', r'(?:calculate|derive|compute|measure) (?:the )?(?:polygon|geometry|patch|footprint) areas?', 'shapely.area'),
    ('euclidean_distance', r'euclidean distances?|pairwise distances?|distance matrix|欧氏距离', 'scipy.spatial.distance.cdist'),
    ('distance_transform', r'distance transform|distance raster|distance from each pixel to', 'scipy.ndimage.distance_transform_edt'),
    ('least_cost_path', r'least cost paths?|shortest paths?', 'scipy.sparse.csgraph.dijkstra'),
    ('spatial_neighbors', r'k nearest neighbou?rs?|nearest neighbou?r search|kd tree', 'scipy.spatial.cKDTree'),
    ('components', r'connected component\w*|contiguous (?:regions|patches)|连通域', 'skimage.measure.label'),
    ('remove_small_objects', r'(?:remove|removing|filter out) (?:isolated|small) (?:patches|objects|components)', 'skimage.morphology.remove_small_objects'),
    ('skeleton', r'skeletoni[sz]\w*|morphological thinning', 'skimage.morphology.skeletonize'),
    ('landscape_metrics', r'landscape metrics?|patch density|edge density|landscape shape index|景观指数', 'pylandstats.Landscape'),
    ('local_g', r'getis ord|hot spot analysis using gi', 'esda.G_Local'),
    ('terrain_slope', r'(?:terrain|topograph\w*|dem|elevation|hillslope) (?:derived )?slopes?|slopes? (?:gradient|angle|aspect)|slopes?.{0,48}(?:dem|srtm|digital elevation model)|(?:dem|srtm).{0,52}slopes?|地形坡度', 'numpy.gradient numpy.hypot numpy.arctan'),
    ('terrain_aspect', r'(?:slope|terrain|topographic|dem|srtm).{0,38}aspect|aspect.{0,36}(?:dem|srtm)|地形坡向', 'numpy.gradient numpy.arctan2'),
    ('band_index', r'ndwi|mndwi|nbr|ndsi|ndbi|ndmi|normalized burn ratio', 'eolearn.features.NormalizedDifferenceIndexTask'),
    ('burn_change', r'dnbr|differenced normalized burn ratio', 'eolearn.features.NormalizedDifferenceIndexTask numpy.subtract'),
    ('precipitation_index', r'spi(?: \d+)?|standardized precipitation index', 'xclim.indices.standardized_precipitation_index'),
    ('drought_index', r'spei|standardized precipitation evapotranspiration index', 'xclim.indices.standardized_precipitation_evapotranspiration_index'),
    ('antecedent_rain', r'antecedent precipitation index', 'xclim.indices.antecedent_precipitation_index'),
    ('dry_spell', r'(?:maximum|longest) (?:consecutive )?dry (?:days|spell)', 'xclim.indices.maximum_consecutive_dry_days'),
    ('pet', r'(?:calculate|derive|estimate|compute) (?:daily |monthly )?(?:pet|potential evapotranspiration)|potential et derivation', 'xclim.indices.potential_evapotranspiration'),
    ('vpd', r'vapor pressure deficit|vapour pressure deficit|compute vpd', 'xclim.indices.vapor_pressure_deficit'),
    ('cumsum', r'cumulative (?:sums?|rainfall|precipitation|pet|totals?|accumulation)|cumsum|累积求和', 'xarray.DataArray.cumsum'),
    ('temporal_diff', r'temporal differenc(?:e|es|ing)|successive differences?|day to day changes?|year to year differences?', 'xarray.DataArray.diff'),
    ('subtraction', r'subtract(?:ion|ing|ed)|(?:absolute|pairwise|pixel wise|paired|band) differences?|(?:compute|calculate|derive) (?:the )?(?:pixelwise |signed )?differences? between|相减', 'numpy.subtract'),
    ('division', r'band division|division of|divid(?:ing|ed) by|ratios? of .{1,32} to', 'numpy.divide'),
    ('multiplication', r'multiply|multiplying|multiplied by|element wise product', 'numpy.multiply'),
    ('time_shift', r'time shifts?|lags? (?:of|from|between|features|variables)|(?:introduce|generate|apply|create) (?:\w+ ){0,3}lags?', 'xarray.DataArray.shift'),
    ('time_window', r'(?:rolling|sliding|moving) (?:\w+ ){0,4}windows?|(?:construct|create) (?:\w+ ){0,4}(?:day|month|hour) windows?', 'xarray.DataArray.rolling'),
    ('peak_time', r'(?:date|day|timing|time|month) of (?:the )?(?:peak|maximum)|argmax', 'xarray.DataArray.argmax'),
    ('transition_matrix', r'transition (?:probability )?(?:matri(?:x|ces)|probabilities)', 'giddy.markov.Markov'),
    ('cross_correlation', r'cross correlations?|ccf|互相关', 'statsmodels.tsa.stattools.ccf'),
    ('autocorrelation', r'temporal autocorrelation|autocorrelation coefficients?|autocorrelation function|acf', 'statsmodels.tsa.stattools.acf'),
    ('smoothing', r'savitzky golay|savgol', 'scipy.signal.savgol_filter'),
    ('gaussian_filter', r'gaussian (?:smoothing|blur|filter\w*)', 'scipy.ndimage.gaussian_filter'),
    ('spectral_density', r'welch(?:.s)? (?:method|spectrum)|power spectral densit\w*', 'scipy.signal.welch'),
    ('theil_sen', r'theil sen|sen.s slope|sen slope', 'scipy.stats.theilslopes'),
    ('covariance', r'covariance (?:matrix|matrices)|(?:compute|estimate) (?:the )?covariance', 'numpy.cov'),
    ('eigendecomposition', r'eigenvectors?|eigenvalues?|eigendecomposition', 'numpy.linalg.eig'),
    ('svd', r'singular value decomposition|svd', 'numpy.linalg.svd'),
    ('descriptive_stats', r'descriptive statistics|summary statistics|distribution stats|summary stats|描述统计', 'scipy.stats.describe'),
    ('ks_test', r'kolmogorov smirnov|ks test|k s test', 'scipy.stats.ks_2samp'),
    ('vif', r'vif|variance inflation factors?', 'statsmodels.stats.outliers_influence.variance_inflation_factor'),
    ('gam', r'generalized additive models?|gams?', 'statsmodels.gam.generalized_additive_model.GLMGam'),
    ('gwr', r'geographically weighted regression|gwr', 'mgwr.gwr.GWR'),
    ('gmm', r'gaussian mixture models?|gaussian mixtures?', 'sklearn.mixture.GaussianMixture'),
    ('gaussian_process', r'gaussian process (?:regression|regressor)', 'sklearn.gaussian_process.GaussianProcessRegressor'),
    ('boosting', r'gradient boost(?:ed|ing) (?:decision )?(?:regression )?trees?|gbdt', 'sklearn.ensemble.GradientBoostingRegressor'),
    ('nonlinear_fit', r'(?:nonlinear|non linear) least squares|(?:fit|fitting) (?:a |the )?(?:double logistic|logistic|exponential|sigmoid|power law|gaussian) (?:function|curve)|curve fitting', 'scipy.optimize.curve_fit'),
    ('f1', r'(?:macro |micro |weighted )?f1(?: score| scores| metric)?', 'sklearn.metrics.f1_score'),
    ('recall', r'recall|true positive rate', 'sklearn.metrics.recall_score'),
    ('precision', r'precision recall|recall precision|precision score', 'sklearn.metrics.precision_score'),
    ('accuracy', r'overall accuracy|classification accuracy', 'sklearn.metrics.accuracy_score'),
    ('kappa', r'(?:cohen.s )?kappa', 'sklearn.metrics.cohen_kappa_score'),
    ('brier', r'brier scores?', 'sklearn.metrics.brier_score_loss'),
    ('r_squared', r'r squared|coefficient of determination|r²', 'sklearn.metrics.r2_score'),
)
PATTERNS = [(name, re.compile(r'(?:\b|(?=[一-鿿]))(?:' + expr + r')(?:\b|(?<=[一-鿿]))', re.I),
             recipe.split()) for name, expr, recipe in _RULES]

# A generic substep cannot stand in for a named specialist method.
_SPECIALIST = re.compile(
    r'\b(?:insar|sbas|interferogram\w*|phase unwrapping|starfm|estarfm|hec ras|swat|'
    r'wavelet\w*|xgboost|lightgbm|lgbm|catboost|lstm|cnn|u net|tcn|convlstm|'
    r'deep learning|neural networks?|dlnms?|copula\w*|bayesian|radiative transfer|quantile delta mapping|causal inference|'
    r'persistent homology|simplicial complex|vietoris|mann kendall|bfast|landtrendr|phase coherence)\b', re.I)
_EDIT = re.compile(r'^(?:updated|changed|replaced|modified|added|removed|revised|renamed|fixed)\b',re.I)


def normalize(text):
    return re.sub(r'[\s_‐‑‒–—−/-]+', ' ', str(text).replace('**', '')).strip()


def supplemental_labels(text):
    text = normalize(text)
    if _EDIT.match(text) or _SPECIALIST.search(text):
        return set()
    labels = {name for name, pattern, _ in PATTERNS if pattern.search(text)}
    if 'stratified_sample' in labels:
        labels.discard('random_sample')
    if 'lomb_scargle' in labels:
        labels.discard('spectral_density')
    if 'twi' not in labels and re.search(r'\b(?:twi|topographic wetness index)\b', text, re.I):
        return set()
    return labels
