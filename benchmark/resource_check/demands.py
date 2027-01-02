"""Extract computational requirements from unresolved plan text, without executing it.

A match is grounded in an action and operand, a mathematical relation, or a
specific output consistent with the stated action. Recipes contain required
components, never suggested functions taken from a submission.
"""
import re
from .methods import normalize, _SPECIALIST

# The same calculation may be described by its result or by its operands.
RECIPES = {
    'saturation_pressure':'xclim.indices.saturation_vapor_pressure',
    'radiance_conversion':'numpy.multiply numpy.add',
    'brightness_temperature':'numpy.divide numpy.add numpy.log',
    'temperature_correction':'numpy.multiply numpy.log numpy.add numpy.divide',
    'zscore':'scipy.stats.zscore',
    'lattice':'libpysal.weights.lat2SW',
    'season_group':'xarray.DataArray.groupby',
    'sign_check':'numpy.multiply numpy.where',
    'difference_in_magnitude':'numpy.abs numpy.subtract',
    'prediction_bias':'numpy.subtract numpy.mean',
    'glm':'mgwr.gwr.GLM',
    'correspondence':'scipy.spatial.cKDTree',
    'trajectory_vector':'numpy.reshape',
    'false_positive_rate':'sklearn.metrics.confusion_matrix numpy.divide',
    'class_precision':'sklearn.metrics.precision_score',
    'accuracy':'sklearn.metrics.accuracy_score',
    'event_date':'xarray.DataArray.min',
    'filter_grid':'xarray.DataArray.where',
    'class_mode':'numpy.unique numpy.argmax',
    'peak_offset':'numpy.argmax numpy.subtract',
    'covariate_join':'pandas.merge',
    'period_split':'xarray.DataArray.sel',
    'occupancy':'numpy.count_nonzero numpy.divide',
    'weighted_rms':'numpy.square numpy.mean numpy.sqrt',
    'coefficient_test':'numpy.logical_and numpy.where',
    'temporal_change':'xarray.DataArray.diff',
    'minimum_value':'numpy.min',
    'maximum_value':'numpy.max',
    'pixel_weight':'numpy.multiply numpy.sum',
    'speed':'numpy.hypot',
    'category_split':'numpy.where',
    'peak_or_trough':'xarray.DataArray.idxmax xarray.DataArray.idxmin',
    'harmonic_signal':'numpy.sin numpy.cos numpy.linalg.lstsq',
    'group_ratio':'pandas.DataFrame.groupby numpy.sum numpy.divide',
    'temporal_group_stats':'pandas.DataFrame.groupby numpy.sum numpy.mean',
    'neighborhood_delta':'xarray.DataArray.shift numpy.subtract numpy.abs numpy.maximum',
    'rank_selection':'xarray.DataArray.argsort',
    'max_composite':'xarray.DataArray.max',
    'mixed_slopes': 'statsmodels.regression.mixed_linear_model.MixedLM',
    'duration_by_zone': 'xclim.indices.run_length.rle xarray.DataArray.groupby numpy.mean',
    'evaporation_band': 'xarray.Dataset.sel',
    'spectral_power': 'numpy.fft.fft numpy.square numpy.abs',
    'exponential_curve': 'scipy.optimize.curve_fit',
    'window_series': 'xarray.DataArray.rolling',
    'time_composite': 'xarray.DataArray.resample',
    'image_header': 'rasterio.open',
    'second_derivative': 'numpy.gradient numpy.where',
    'joint_support': 'rasterio.warp.reproject xarray.align',
    'tile': 'xarray.DataArray.chunk',
    'band_index': 'eolearn.features.NormalizedDifferenceIndexTask',
    'difference': 'numpy.subtract',
    'absolute_difference': 'numpy.subtract numpy.abs',
    'relative_change': 'numpy.subtract numpy.divide',
    'proportion': 'numpy.count_nonzero numpy.divide',
    'overlap': 'shapely.intersection shapely.area',
    'area_share': 'shapely.intersection shapely.area numpy.divide',
    'jaccard': 'numpy.logical_and numpy.logical_or numpy.count_nonzero numpy.divide',
    'weighted_reduction': 'numpy.average',
    'accumulation': 'xarray.DataArray.cumsum',
    'total': 'numpy.sum',
    'range': 'numpy.ptp',
    'argmin': 'xarray.DataArray.idxmin',
    'argmax': 'xarray.DataArray.idxmax',
    'adjacent_change': 'xarray.DataArray.diff numpy.where',
    'change_count': 'xarray.DataArray.diff numpy.count_nonzero',
    'temporal_rate': 'xarray.DataArray.differentiate',
    'event_lag': 'xarray.align numpy.subtract',
    'event_window': 'xarray.DataArray.sel',
    'time_overlap': 'xarray.align',
    'onset': 'xclim.indices.run_length.first_run',
    'run_length': 'xclim.indices.run_length.rle',
    'integral': 'xarray.DataArray.integrate',
    'count_condition': 'numpy.count_nonzero',
    'filter': 'xarray.DataArray.where',
    'class_intervals': 'numpy.digitize',
    'grouping': 'pandas.DataFrame.groupby',
    'subset': 'xarray.Dataset.sel',
    'projection': 'rasterio.warp.reproject',
    'rectangle': 'shapely.box',
    'partition': 'geopandas.overlay',
    'polygon_area': 'shapely.area',
    'grid_weighted_area': 'pyproj.Geod.polygon_area_perimeter numpy.multiply numpy.sum',
    'gradient': 'numpy.gradient',
    'vector_magnitude': 'numpy.hypot',
    'laplacian': 'skimage.filters.laplace',
    'convolution': 'scipy.ndimage.convolve',
    'cosine_similarity': 'numpy.dot numpy.sqrt numpy.divide',
    'angle_delta': 'numpy.subtract numpy.sin numpy.cos numpy.arctan2',
    'stream_order': 'pysheds.grid.Grid.stream_order',
    'flow_network': 'pysheds.grid.Grid.flowdir pysheds.grid.Grid.accumulation pysheds.grid.Grid.extract_river_network',
    'drainage': 'pysheds.grid.Grid.catchment',
    'unwrapping': 'skimage.restoration.unwrap_phase',
    'wind_components': 'xclim.indices.uas_vas_to_sfcwind',
    'humidity': 'xclim.indices.relative_humidity',
    'aridity': 'xclim.indices.aridity_index',
    'precipitation_memory': 'xclim.indices.antecedent_precipitation_index',
    'vapor_deficit': 'xclim.indices.vapor_pressure_deficit',
    'ndvi_output': 'eolearn.features.NormalizedDifferenceIndexTask',
    'season_length': 'numpy.subtract',
    'ols_trend': 'scipy.stats.linregress',
    'lag_correlation': 'statsmodels.tsa.stattools.acf',
    'monte_carlo_shuffle': 'numpy.random.Generator.permutation',
    'dispersion': 'numpy.std',
    'heterogeneity_sd': 'numpy.std rasterstats.zonal_stats',
    'piecewise_fit': 'numpy.maximum numpy.linalg.lstsq scipy.optimize.minimize',
    'did': 'numpy.mean numpy.subtract',
    'change_matrix': 'sklearn.metrics.confusion_matrix',
    'bounded_decision': 'numpy.where',
    'binary_decision': 'numpy.logical_and numpy.where',
    'producer_accuracy': 'sklearn.metrics.recall_score',
    'nse': 'numpy.mean numpy.subtract numpy.square numpy.sum numpy.divide',
    'tensor': 'numpy.stack',
    'feature_table': 'xarray.Dataset.to_dataframe',
    'collocate': 'pandas.merge_asof',
    'data_ingestion': 'xarray.open_dataset',
    'correlation_check': 'scipy.stats.pearsonr',
    'crs_grid': 'rasterio.warp.reproject',
    'chunk': 'xarray.DataArray.chunk',
    'independent_groups': 'scipy.stats.ttest_ind',
    'constrained_fit': 'scipy.optimize.minimize',
    'product': 'numpy.multiply', 'quotient': 'numpy.divide',
    'sum_terms': 'numpy.add', 'logarithm': 'numpy.log', 'root': 'numpy.sqrt',
    'power': 'numpy.power','modulus': 'numpy.abs', 'maximum': 'numpy.maximum',
    'minimum': 'numpy.minimum',
}
# Match an action and a property of its object in the same clause. Keep the
# qualifying phrases in the output so that reviews can trace each decision.
_COMPUTE = r'comput\w*|calculat\w*|estimat\w*|determin\w*|derive\w*|quantif\w*|construct\w*|measur\w*|obtain|derivation|generate|creat\w*|evaluat\w*|assess\w*|extract\w*|find|identify|detect\w*|defin\w*|计算|求取|提取'
_COMPARE = r'compar\w*|contrast\w*|check\w*|test\w*|verify|evaluat\w*|validat\w*|examine|assess\w*|比较|检验'
_FILTER = r'filter(?:ing)?|subset(?:ting)?|retain(?:ing)?|exclud(?:e|ed|ing)|discard(?:ing)?|omit|remov(?:e|ing)|restrict(?:ing)?|keep|screen(?:ing)?|筛选|剔除'
_USE = r'apply|perform|use|implement|run|fit|fitting|solve|via|using|conduct'
_FIELDS = r'dem|pixels?|grid cells?|observations?|images?|series|bands?|measurements?|values?|stations?|epochs?|records?|scenes?|cells?|rasters?|data|years?|time steps?|locations?|samples?|points?|dates?|regions?|areas?|sites?|gauges?|granules?|layers?|properties|classes|features?|flags?|retrievals?'
_RULES = (
    (r'fit|fitting|estimate|model',r'exponential decay (?:curve|model|function)', 'exponential_curve'),
    (r'construct|create|define|generate|extract',r'(?:spatiotemporal|fixed length|fixed width|sliding|overlapping) (?:time |temporal )?windows?', 'window_series'),
    (r'construct|assemble|produce|create|generate',r'monthly .{0,26}time series|monthly composites?|annual composites?', 'time_composite'),
    (r'inspect|verify|check|examine',r'(?:metadata .{0,16}geotiff|geotiff .{0,16}metadata|raster metadata)', 'image_header'),
    (_COMPUTE, r'inflection points? .{0,40}(?:d²|second derivative)', 'second_derivative'),
    (r'align|harmonize|harmonise|co register',r'common (?:spatiotemporal|spatial temporal) (?:support|grid|resolution)', 'joint_support'),
    (r'partition|divide|split|implement|perform',r'(?:square |overlapping |spatial )?tiles\b|tile based (?:parallelization|computation|processing)','tile'),
    (_COMPUTE,r'power spectrum|spectral power','spectral_power'),
    (_COMPUTE, r'wind speed (?:magnitude )?from .{0,28}(?:components|u and v)|wind speed.{0,35}sqrt', 'speed'),
    (_COMPUTE, r'(?:phase|onset|temporal|phenological) lag (?:analysis|calculation|between|time|error)|time to (?:peak|saturation)|time between (?:the )?(?:first|last|two|onset|events?)', 'event_lag'),
    (_COMPUTE, r'peak month and trough month|timing of maximum and minimum|dates? of (?:both )?maxima and minima', 'peak_or_trough'),
    (_COMPUTE, r'(?:seasonal|annual|diurnal) harmonics?|harmonic (?:phase|amplitude|coefficients?|seasonal basis)', 'harmonic_signal'),
    (_COMPUTE, r'(?:minimum value|minimum burn|minimum .{0,18}date)', 'minimum_value'),
    (_COMPUTE, r'(?:maximum value|maximum .{0,18}across|maximum .*among)', 'maximum_value'),
    (r'separate|split|flag|mark|indicate|encode|recode|identify|binary',r'(?:dn|wat|class|code|flag|qa|quality|saturat\w*|value|datamask|condition|pixels?) .{0,35}(?:[<>≤≥=]+) *\d+', 'category_split'),
    (_COMPUTE, r'(?:epoch to epoch|time step|interannual|year to year|day to day|successive) (?:deltas?|differences?|changes?)|(?:difference|change) (?:in|of) (?:the )?(?:accumulated|cumulative) .{1,25}|first order difference', 'temporal_change'),
    (_COMPUTE, r'absolute .{0,20}difference .{0,65}(?:neighbors|neighbours)', 'neighborhood_delta'),
    (r'weight|multiply|compute|derive|calculate',r'area weighted|weight .{1,30} by .{0,18}(?:area|weight)|area of .{0,32}pixels?', 'pixel_weight'),
    (r'apply|calculate|aggregate|compose|via|using',r'max operator|maximum value composite|maximum compositing', 'max_composite'),
    (r'order|sort|rank|select|choose|retain',r'top \d+ (?:cells|pixels|samples|days|years|values|scores|sites|features)|descending order|ascending order', 'rank_selection'),
    (_COMPUTE, r'saturation vapou?r pressure', 'saturation_pressure'),
    (r'convert\w*|calibrat\w*|conversion|apply', r'spectral radiance|gain (?:and )?(?:offset|bias)|digital numbers? to radiance|scale factor and offset', 'radiance_conversion'),
    (r'convert\w*|calculat\w*|derive|temperature|brightness|conversion|apply', r'brightness temperatures?|radiance to bt|inverse planck', 'brightness_temperature'),
    (r'calculate|compute|derive|apply|correct\w*|retrieval|convert', r'single channel (?:lst|algorithm|formula)|emissivity corrected lst|lst from bt', 'temperature_correction'),
    (_COMPUTE, r'z scores?|zscore|standard scores?', 'zscore'),
    (r'create|build|construct|form|compute', r'(?:adjacency|neighbou?rhood|contiguity) (?:graph|matrix).{0,50}(?:4 8|connectivity|lattice|grid)', 'lattice'),
    (r'assign|group|split|separate|label|divide|bin', r'(?:to|into|by) (?:a |the )?(?:season|calendar month|year|quarter)s?', 'season_group'),
    (_COMPARE,r'sign (?:agreement|consistency|concordance)|signs? of (?:the )?(?:coefficients?|effects?|slopes?)|same sign|opposite signs?|directional consistency of .{0,15}coefficients?|符号一致', 'sign_check'),
    (_COMPARE,r'(?:coefficient|slope|effect) magnitudes? (?:across|between|of)', 'difference_in_magnitude'),
    (_COMPUTE,r'(?:systematic|prediction|model|simulation|estimation|retrieval) bias|bias between (?:the )?(?:observed|predicted|estimated|simulated)', 'prediction_bias'),
    (_USE+r'|model\w*',r'generali[sz]ed linear models?|glm\b','glm'),
    (r'match\w*|pair\w*|assign|choose|find|select',r'nearest (?:available )?(?:centroid|point|station|site|pixel|neighbou?r|gauge|control|sample)|closest (?:station|pixel|gauge|centroid)', 'correspondence'),
    (r'reshape|flatten|assemble|form|construct', r'temporal vector|trajectory vector|one dimensional vector|single observation table', 'trajectory_vector'),
    (_COMPUTE+'|'+_COMPARE,r'false positive rates?|false alarm rates?|commission error rates?', 'false_positive_rate'),
    (_COMPUTE+'|'+_COMPARE,r'precision and (?:false|recall)|precision of (?:the )?(?:predicted|detected|positive)', 'class_precision'),
    (_COMPUTE+'|'+_COMPARE,r'prediction accuracy|predictive accuracy|per class accuracy|accuracy score|class accurac\w*', 'accuracy'),
    (_COMPUTE,r'minimum .{0,35}(?:date|burndate|day|doy)|earliest .{0,12}date', 'event_date'),
    (r'apply|use|set|exclude|select|remove|flag|isolate|keep|assign|determine|restrict', r'(?:datamask|dn|valid|class|code|wat|qa|qc|flag|quality|status|land cover) *(?:==?|>=?|<=?|≥|≤) *\d+', 'filter_grid'),
    (r'assign|select|determine|calculate|identify',r'dominant (?:land cover|land use|pixel) class|most frequent class', 'class_mode'),
    (_COMPUTE,r'(?:peak|phase) lag error|time difference between (?:the )?peaks?|lags? between .{0,22}peaks?', 'peak_offset'),
    (r'integrate|combine|link|attach|add|incorporate',r'covariates (?:into|with|to)|(?:yield|census|demographic) data|socioeconomic (?:variables|data)', 'covariate_join'),
    (r'holdout|train|split|hold out|partition|reserve|separate', r'temporal holdout|testing period|training (?:years|period)|test period|training and test|temporal split', 'period_split'),
    (_COMPUTE,r'fraction of (?:valid |burned |affected |impervious )?(?:land|time|pixels|area)|(?:percentage|proportion) of (?:the )?(?:historical|total|study|area|observations)', 'occupancy'),
    (_COMPUTE,r'root mean square|rms error', 'weighted_rms'),
    (_COMPUTE, r'(?:(?:absolute|unsigned) (?:\w+ ){0,3}(?:difference|deviation|error)s?|绝对差)', 'absolute_difference'),
    (_COMPUTE, r'(?:relative|percentage|percent|fractional) (?:change|increase|decrease|reduction)s?', 'relative_change'),
    (_COMPUTE, r'(?:differences? (?:between|from|in|of|maps?)|(?:signed|elevation|angle|year|temperature|scene|band|intensity|slope|date|phase|pairwise|bias|seasonal|lag|coefficient) differences?|(?:measurement|prediction|forecast) errors?|差值)', 'difference'),
    (_COMPUTE, r'(?:proportion|fraction|percentage|share) of (?:\w+ ){0,4}(?:'+_FIELDS+r'|transitions?|events?|time|days?|nights?)|(?:pixel|intra pixel|urban|class|impervious|forest|built up|snow|cropland|vegetation|class area) fraction|占比', 'proportion'),
    (_COMPUTE, r'(?:(?:spatial|geometric|polygon|areal|area) overlap|overlap between .{0,55}(?:polygons?|areas?|zones?|regions?|boundaries|hotspots?))', 'overlap'),
    (_COMPUTE, r'(?:overlap (?:fraction|percentage|area share)|area fraction|fraction of (?:the )?area)', 'area_share'),
    (_COMPUTE+'|'+_COMPARE, r'jaccard|intersection over union|iou\b|交并比', 'jaccard'),
    (_COMPUTE+r'|weight|combine|assign|apply', r'(?:weighted (?:composite|estimate|value|centroid)|weight .{1,40}values by|area weighted (?:statistic|reduction)|加权平均)', 'weighted_reduction'),
    (_COMPUTE, r'cumulative (?:loss|burned|burnt|impervious|change|exposure|deficit|precipitation|demand|flux|consumption|evaporative|conversion|dust)|累积量', 'accumulation'),
    (_COMPUTE, r'total (?:area|weight|volume|duration|number|burned area|rainfall|precipitation|length)', 'total'),
    (_COMPUTE, r'(?:seasonal|annual|diurnal) amplitude|(?:thermal|temperature|daily|annual) range|极差', 'range'),
    (_COMPUTE, r'(?:year|month|date|day|decade|timing|time) (?:of|with) (?:the )?(?:highest|largest|maximum|peak)|peak .{0,24}(?:date|timing|month)|峰值时间', 'argmax'),
    (_COMPUTE, r'(?:year|month|date|day|timing|time) (?:of|with) (?:the )?(?:lowest|smallest|minimum)|first conversion year', 'argmin'),
    (_COMPUTE+r'|track|flag|reconstruct', r'(?:change events?|transitions?) (?:between|from|per|in|for)|(?:class|land cover|annual|temporal|pixel) (?:change events?|transitions?|changes?)|year (?:over|to) year (?:change|transition)|变化检测', 'adjacent_change'),
    (_COMPUTE, r'(?:frequency|number|fraction) of (?:\w+ ){0,3}transitions?|transition (?:counts?|frequency)', 'change_count'),
    (_COMPUTE, r'rate of change|temporal rate|rate of (?:increase|decrease)|time derivative|变化率', 'temporal_rate'),
    (_COMPUTE+r'|align|match|pair|extract', r'lag (?:days?|time|duration|hours?|between)|(?:time|temporal|phenological|onset|response|day|peak|discharge) lag(?:s| calculation)?|elapsed time|time (?:gap|offset|delay) between|时差', 'event_lag'),
    (r'extract|pair|select|slice|isolate|limit|restrict|subset|filter|assign',r'(?:within|over|during|from|by) .{0,39}(?:days?|months?|hours?|windows?|years?|dates?|periods?)', 'event_window'),
    (r'ensure|verify|check|align\w*|match\w*|pair\w*|synchroni[sz]\w*|restrict|keep|retain|identify|validate|use|validation', r'temporal (?:intersection|overlap|coincidence)|(?:overlap\w*|concurrent|coincident|common|matching|shared) (?:dates?|days?|years?|periods?|timestamps?|time windows?)|时间交集','time_overlap'),
    (r'match|pair|collocat\w*|link|align|find', r'(?:closest|nearest) (?:available )?(?:day|date|time|overpass|observation|acquisition)|within [±\d. ]+ (?:hours|days|minutes)', 'collocate'),
    (_COMPUTE+r'|mark|flag', r'crosses? \d+%|first (?:date|day|occurrence|time|year|month) (?:where|when|with|above|below|that|of)|first exceedance|首次超过', 'onset'),
    (_COMPUTE+r'|flag', r'consecutive (?:days?|hours?|months?|years?|periods?|steps?|observations?)|(?:duration|persistence|length) of (?:\w+ ){0,3}(?:episodes?|events?|runs?|spells?)|连续天数', 'run_length'),
    (_COMPUTE+r'|integrate', r'integral|area under (?:the )?(?:curve|trajectory)|integrate .{0,38}over time|time integration|时间积分', 'integral'),
    (_COMPUTE, r'number of (?:\w+ ){0,3}(?:days|events|pixels|occurrences|observations|episodes)|(?:frequency|occurrence) of (?:\w+ ){0,3}(?:events|exceedances|floods|occurrences)|(?:event|recession|inundation|flood|fire|occurrence) frequency|发生频次', 'count_condition'),
    (_FILTER, _FIELDS+r'|quality|water|snow|forest|invalid|stable|latitude|clouds?|lunar irradiance|irrigation status|像元|异常值', 'filter'),
    (r'apply|preprocess|perform|enforce|implement|use|select|utilize',r'quality (?:flags?|bits?|control flags?|assessment bits?)|qa bits?|qa flags?|quality assurance flags?', 'filter'),
    (r'create|separate|assign|form|partition|defin\w*|bin|split|categorize|divide|discreti[zs]e|reclassify|stratif\w*|划分',r'(?:elevation|temperature|terrain|categorical|land use|land cover|precipitation|slope|aod) (?:bins?|groups?|categories|bands?|zones?|classes|strata)|into .{0,27}(?:ranges|bins|intervals|classes|categories|strata)|高程带', 'class_intervals'),
    (r'group|stratify|stratification|segregate|partition|split|separate|segment',r'(?:by|across|within|into|based on) .{0,35}(?:classes|strata|groups|regimes|zones|biomes|types|regions|status|cover|intensity|categories|bands|season)|stratified (?:comparative|comparison|validation)|group definition', 'grouping'),
    (r'select|extract|subset|slice|isolate|retain|retrieve|query|sample|obtain|extraction',r'(?:precipitation|salinity|discharge|snow cover|groundwater|water quality|nitrogen|soil moisture|irradiance|vegetation|temperature|reflectance|backscatter|spectral bands?|soil water|geographic layers|topograph\w* covariates?|satellite imagery|elevation data\w*|aod|fpar|lai|albedo|evaporation|wind vector|swc|影像|波段)', 'subset'),
    (r'(?:harmoni[zs]|reproject|transform|align|convert|unify)\w*', r'coordinate (?:reference|system)|spatial projections?|crs|common projection|坐标系','projection'),
    (r'define|delimit|create|specify|establish|select|set|construct|use|cover|restrict|bound\w*|roi|extent|region|范围',r'bounding (?:box|rectangle|coordinates)|rectangular (?:area|extent|region)|latitudinal.{0,32}longitudinal|[°º]\s*[ns].{0,64}[°º]\s*[ew]|矩形范围','rectangle'),
    (r'overlay|intersect|overlaying|intersecting|intersection',r'boundaries|polygons?|regions?|zones?|footprints?|features?|maps?|catchments?|spatial units?|administrative|land use|ecoregions?', 'partition'),
    (_COMPUTE, r'(?:areas? of (?:each |individual |the )?(?:polygons?|patches|regions|footprints)|polygon area|area per polygon)', 'polygon_area'),
    (_COMPUTE+r'|weight|weighting',r'geodesic (?:weighting|areas?)|ellipsoidal area', 'grid_weighted_area'),
    (_COMPUTE,r'(?:spatial|horizontal|vertical|surface|terrain|temperature|elevation|local|image) gradients?|gradient (?:field|vectors?|magnitude|statistics)|梯度场','gradient'),
    (_COMPUTE,r'(?:vector|gradient|wind|velocity|flow) magnitude|wind speed .{0,55}(?:u10|u component|zonal)|vector norm','vector_magnitude'),
    (_COMPUTE+r'|apply',r'laplacian(?! matrix| graph)|spatial divergence of .{0,30}gradients?', 'laplacian'),
    (r'apply|convolv\w*|use|perform|via|using',r'convolv\w*|convolution kernel|convolution of','convolution'),
    (_COMPUTE+r'|compare|similarity',r'cosine similarity|cosine of (?:the )?angle|余弦相似度','cosine_similarity'),
    (_COMPUTE,r'angular difference|angle difference|phase difference|circular difference','angle_delta'),
    (_COMPUTE+'|'+_USE+r'|assign\w*|order\w*',r'strahler|stream (?:orders?|ordering)','stream_order'),
    (_COMPUTE+r'|delineate|build|route|establish|extract|execute',r'(?:flow|stream|drainage|river) networks?|flow routing|d8 routing|河网','flow_network'),
    (r'delineat\w*|delineation|derive',r'catchments?|watersheds?|drainage basins?', 'drainage'),
    (_USE+r'|unwrap\w*',r'phase unwrapping|unwrap (?:the )?(?:interferometric )?phase','unwrapping'),
    (_COMPUTE,r'wind speed.{0,80}(?:wind direction|direction|u10|v10)|wind components to wind speed', 'wind_components'),
    (_COMPUTE,r'relative humidity', 'humidity'),
    (_COMPUTE,r'aridity index(?! [<>])|干旱指数', 'aridity'),
    (_COMPUTE,r'antecedent precipitation indices', 'precipitation_memory'),
    (_COMPUTE+r'|tag|calculate',r'vpd|vapour pressure deficit', 'vapor_deficit'),
    (_COMPUTE+r'|extract',r'growing season length|length of (?:the )?growing season','season_length'),
    (_COMPUTE+'|'+_USE+r'|model|trend|calculate|compare|estimation',r'linear trends?|trend slopes?|recovery slopes?|linear fits?|least squares fit|线性趋势','ols_trend'),
    (_COMPUTE,r'lag \d+ (?:serial )?autocorrelation|serial autocorrelation|autocorrelations?', 'lag_correlation'),
    (_COMPUTE+'|'+_USE+r'|permute\w*|shuffl\w*|randomize',r'permutations?|shuffl\w*|randomiz\w* (?:order|labels|dates)|置换分布','monte_carlo_shuffle'),
    (_COMPUTE+r'|based|use',r'stddev|std dev|stdev|standard deviations','dispersion'),
    (_COMPUTE+'|'+_USE,r'(?:breakpoint|piecewise linear|segmented linear) (?:detection|analysis|regression|model|fit)', 'piecewise_fit'),
    (_COMPUTE+'|'+_USE+r'|estimation',r'difference in differences?|did effect|双重差分', 'did'),
    (_COMPUTE+r'|compare|cross tabulat\w*',r'(?:confusion|change|transition|contingency) tables?|cross tabulat\w*|class to class changes', 'change_matrix'),
    (_COMPUTE,r'producer[’\x27]?s accuracy|producer accuracy','producer_accuracy'),
    (_COMPUTE,r'nash sutcliffe|nse\b','nse'),
    (r'assemble|construct|form|build|create|combine|organize|convert|pack|align',r'(?:joint|feature|multichannel|time series|spatial|multispectral|multi channel) tensors?|data cube|feature cube','tensor'),
    (r'assemble|construct|form|build|create|extract|generate|convert',r'feature tables?|pixel level table|panel (?:data|table)|dataframe|design matrix|特征表','feature_table'),
    (_USE+r'|chunk\w*',r'(?:spatial |time )?chunk(?:ed|ing|s)?','chunk'),
    (_USE+r'|solve|optimi[sz]\w*|minimi[sz]\w*',r'constrained minimi[sz]ation|(?:constrained|numerical) optimi[sz]ation|objective function|loss function','constrained_fit'),
)

def _phrase(term):
    return re.compile(r'(?<![a-z0-9])(?:'+term+r')(?![a-z0-9])', re.I)


_PATTERNS = [(_phrase(action), _phrase(obj), label) for action,obj,label in _RULES]
_COMPLEX = _phrase(
    r'phase randomiz\w*|convolutional|heterogeneous treatment|synthetic validation|'
    r'frequency domain|geophysical model|inversion|single swath|multi burst|'
    r'coherence estimation|change point|nonlinear model|ancova|fast fourier|'
    r'hydrologic\w* model|topographical correction|graph based|stochastic simulation|'
    r'conformal prediction|exponential decay(?! curve| function| model)|gaussian process|bivariate smooth|'
    r'loess(?! terrain| soil| plateau)|lowess|pettitt|bfast\w*|band pass|wald test|chow test|confidence intervals?|'
    r'state space|conceptual hydrological model|birth death|prediction intervals?|'
    r'graph where|eigenmodes?|betti|homology|ricci|quantum|persistent topology|manifold learning|umap|'
    r'shap|grad cam|variational|efficientnet|encoder|transformer|deep network|'
    r'(?:neural|convolutional|recurrent|adversarial) networks?|model training|fine tun\w*|'
    r'dtw|dynamic time warping|path coefficients?|variogram|kriging|'
    r'counterfactual|propensity score|monte carlo|causal discovery|psinsar|'
    r'coregister\w*|interferometric|terrain correction|sac sma|goldstein|'
    r'spectral coherence|cross spectral|phase locking|kernel density|'
    r'graph regularization|motif mining|optimal transport|kalman|shapley|'
    r'mahalanobis|random fields?|gradient boosting|recurrent|survival analysis|'
    r'large language model|custom (?:algorithm|solver|model)|unknown (?:method|algorithm|procedure|solver)')
_NEGATIVE = re.compile(
    r'\b(?:do not|does not|must not|never|should not|cannot|avoid|instead of|unavailable|placeholder|'
    r'not used|not computed|without computing|no need|rather than|replaced|removed|limitation|misalignment caveat|'
    r'not required|skip|forbidden|unsupported|impossible|failed to)\b|无需|禁止|不计算', re.I)
_DECIDE = _phrase(r'if|when|whether|decide|reject\w*|accept\w*|flag\w*|select\w*|'
                  r'check\w*|criteria|criterion|supported|falsif\w*|判断|判定')
_LIMIT = re.compile(r'(?:[<>≤≥≠]|(?:at least|above|below|exceed\w*|less than|greater than)\s+)\s*[−+-]?(?:\d+|\.\d+)', re.I)
_ARITH = {
    '+':'sum_terms', '-':'difference', '*':'product', '/':'quotient',
    '^':'power', '²':'power', '³':'power', 'sqrt':'root', 'log':'logarithm',
    'ln':'logarithm', 'abs':'modulus', 'max':'maximum', 'min':'minimum',
    'Σ':'total', '∑':'total',
}
_EXPRESSION = re.compile(r'(?<![<>=!])(?:=|≈|:=)(?!=)\s*([^;:。\n]{3,160})')
_OPERATOR = re.compile(
    r'(?<=[\w)\]}|])\s*([+*/^-])\s*(?=[\w({|])|'
    r'\b(sqrt|log|ln|abs|max|min)\s*\(|([²³Σ∑])')
_OUTPUTS = (
    (r'optical indices|spectral index|vegetation index', r'ndvi\b|normalized difference vegetation', 'ndvi_output'),
    (r'spectral index',r'\b(?:ndwi|ndmi|ndsi|ndbi|nbr)\b','band_index'),
    (r'(?:validate|verify|compare)',r'\bpearson\b','correlation_check'),
    (r'(?:preprocess|harmoni[sz]e|align)',r'\b(?:reprojected|reprojection|common crs)\b','crs_grid'),
    (r'(?:precipitation|rainfall) extraction',r'\b(?:accumulation|accum|total)\b','total'),
    (r'(?:derive|compute|calculate|construct)', r'\b(?:et pet residual|absolute deviation|temperature difference)\b','difference'),
    (r'constrained fraction heterogeneity',r'(?:standard deviation|stddev|std dev)', 'heterogeneity_sd'),
    (r'(?:directional correlation|independent validation check)',r'\bpearson\b','correlation_check'),
)


def _fields(items, keys):
    if not isinstance(items, list):
        return ''
    return normalize(' '.join(str(row.get(k) or '') for row in items
                              if isinstance(row, dict) for k in keys))


def _equations(raw):
    """Recognize explicit arithmetic without evaluating text or loading named functions."""
    raw = raw.replace('−','-').replace('×','*').replace('·','*').replace('÷','/')
    raw = re.sub(r'\\(?:cdot|times)\b','*',raw).replace(chr(92),'')
    raw = raw.replace('**','').replace(chr(96),'').replace('$','').replace('\\times','*')
    for match in _EXPRESSION.finditer(raw):
        rhs = re.split(r'[,;] |[.](?:\s|$)|\s+(?:for|using|where|over|and|at|with|from|by|to|per)\s+',match[1])[0]
        if re.search(r'\b(?:https?|EPSG|GEE|LANDSAT|MODIS|Sentinel|ERA5|WGS|NASA|COPERNICUS|UTC|CHIRPS)\b',rhs,re.I):
            continue
        if not re.search(r'[^\W\d]',rhs) or re.search(r'(?:https?:|/km|/day|/m2|/year|/yr|/s\b|/h\b)',rhs):
            continue
        if re.search(r'\b(?:[a-zA-Z]{2,})\d*[-/]\d{1,4}\b',rhs) and ' ' not in rhs:
            continue
        terms = {next(v for v in m.groups() if v) for m in _OPERATOR.finditer(rhs)}
        if '-' in terms and re.search(r'\b[a-z]{2,}-[a-z]{2,}\b',rhs):
            terms.discard('-')
        if terms and re.search(r'[+*/^-]',rhs):
            funcs = re.findall(r'\b([a-zA-Z]{3,})\s*\(',rhs)
            if any(f not in _ARITH for f in funcs):
                continue
            if '|' in rhs:
                terms.add('abs')
            for op in sorted(terms):
                yield _ARITH[op], rhs.strip()


def extract_demands(step, part, *, explicit=False):
    """Return the evidence for one unresolved component; never relax another component."""
    description = str(step.get('description') or step.get('step') or '')
    name = str(step.get('step_name') or step.get('operation') or '')
    raw = str(part) if explicit else description or name
    if not explicit and name and not raw.startswith(name) and normalize(name) != normalize(raw):
        raw = name + ': ' + raw
    text = normalize(raw)
    if re.search(r'\b(?:train\w*|fine tune|simulate|fit) .{0,52}\b(?:classifier|network|neural|machine learning|hybrid|supervised|conceptual|physical|prediction model|discharge model)',text,re.I):
        return {}
    if not explicit and step.get('inputs') and re.search(r'\b(?:joint decision|decision rule)\b',text,re.I):
        evidence = _fields(step['inputs'], ('data_type','role','source_id'))
        if (re.search(r'test result|statistic|coefficient',evidence,re.I)
                and re.search(r'\b(?:support|accept|reject|falsif\w*)\b',text,re.I)
                and re.search(r'\bp\s*[<>≤≥]|p value',text,re.I)
                and not _SPECIALIST.search(text)
                and not re.search(r'\b(?:train|fit|estimate|recompute|run|perform|implement|ignore)\b',text,re.I)):
            return {'coefficient_test':{'source':'upstream_statistics','evidence':(evidence+' | '+text)[:240]}}
    if not text or _NEGATIVE.search(text) or _SPECIALIST.search(text) or _COMPLEX.search(text):
        return {}
    if re.match(r'^(?:changed|updated|added|modified|renamed|fixed|revised)\b',text,re.I):
        return {}
    requirements = {}

    def add(label, source, quote):
        requirements.setdefault(label, {'source':source, 'evidence':quote.strip()[:240]})

    constraints = step.get('operation_constraints')
    constraints = constraints if isinstance(constraints,dict) else {}
    outputs = _fields(step.get('outputs'), ('id','data_type','role','name'))
    inputs = _fields(step.get('inputs'), ('data_type','role','source_id'))
    for key, value in (('outputs', outputs), ('required_output_semantics',
                       normalize(constraints.get('required_output_semantics') or '')),
                       ('description', normalize(description) if explicit else '')):
        if value and not _NEGATIVE.search(value):
            for action, result, label in _OUTPUTS:
                if re.search(action,text,re.I) and re.search(result,value,re.I):
                    add(label,key,value)

    if not explicit and not re.search(r're running|run again|refit|perform .{0,30}test|fit a model',text,re.I) and re.search(r'statistic|p value|test result|test outcome|coefficient|significance|inference result', inputs, re.I):
        if re.search(r'\b(?:if|whether|determine|verify|check|reject|accept|validate)\b',text,re.I) and re.search(
                r'significan\w*|p values?|confidence intervals?',text,re.I) and re.search(
                r'positive|negative|higher|lower|greater|weaker|steeper|direction|signs?|falsif\w*|support\w*|primary test|rival|control',text,re.I):
            add('coefficient_test','upstream_statistics',inputs+' | '+text)
    if explicit:
        if re.search(r'(?:slope difference comparison|trend slope comparison)',text,re.I) and re.search(
                r'mixed.effects?.{0,65}interaction',description,re.I):
            return {'mixed_slopes': {'source':'description','evidence':description[description.lower().find('mixed'):][:220]}}
        if re.search(r'(?:persistence duration|anomaly persistence)',text,re.I) and re.search(
                r'persist above .{0,50}threshold',description,re.I) and 'duration' in description.lower():
            add('duration_by_zone','description',description)
        if re.fullmatch(r'use base dataset for et',text,re.I) and re.search(
                r'evaporation.{0,64}band',description,re.I):
            add('evaporation_band','description',description)
        if re.search(r'calculate lag and tag',text,re.I) and re.search(r'peak|event',inputs,re.I):
            add('event_lag','inputs',inputs)
            add('covariate_join','required_operation',text)
        if re.search(r'stratified (?:detection efficiency|success rate|event frequency) calculation',text,re.I):
            if re.search(r'ratio',description,re.I) and re.search(r'grouped|groupby|per zone',description,re.I):
                add('group_ratio','description',description)
        if re.fullmatch(r'temporal aggregation of precipitation totals',text,re.I):
            add('temporal_group_stats','required_operation',text)
        if re.fullmatch(r'linear trend estimation',text,re.I):
            add('ols_trend','required_operation',text)
        if re.fullmatch(r'data ingestion',text,re.I) and re.search(r'load|access|read|retrieve|open',normalize(description+' '+str(step.get('required_operation') or constraints.get('required_operation'))),re.I):
            add('data_ingestion','required_operation',text)
        if re.search(r'group comparison|slope difference comparison|trend slope comparison',text,re.I) and re.search(r'\b(?:independent|two groups|group a|group b)\b',text+' '+description,re.I):
            add('independent_groups','required_operation',text)
    for clause in re.split(r'[;。\n]|(?<=[a-zA-Z0-9)])\.\s+(?=[A-Z])',raw):
        sentence = normalize(clause)
        if not sentence:
            continue
        for action, obj, label in _PATTERNS:
            phrase = obj.search(sentence)
            if not phrase:
                continue
            verb = action.search(sentence)
            if not verb or abs(verb.start() - phrase.start()) > 130:
                continue
            if label in {'filter','subset','drainage','event_window','event_lag','gradient',
                         'total','flow_network','vapor_deficit','proportion','temporal_rate'}:
                if phrase.start() < verb.start() or phrase.start() - verb.end() > 60:
                    continue
                prefix = sentence[:verb.start()].rstrip().lower()
                if prefix.split()[-1:] in (['a'], ['the'], ['of'], ['previously'], ['already']) and verb[0].lower() in {'filter','subset'}:
                    continue
                if label=='filter' and re.search(r'(?:spectral|signal|temporal|smooth|wave|smoothing|pass|frequency) filter|filtered (?:scenes|datasets?)',sentence,re.I):
                    continue
                if label=='subset' and re.search(r'(?:representative|contrast|sites?|aquifers?|basins?|model|predictors?)',sentence,re.I):
                    continue
            if label == 'accuracy' and not re.search(r'\b(?:class\w*|binary|labels?|categorical|prediction accuracy score)\b',text,re.I):
                continue
            if label == 'brightness_temperature' and not re.search(r'convert|radiance|to brightness|calibration|thermal conversion|k1|k2|planck',text,re.I):
                continue
            if label == 'ols_trend' and re.search(r'compare .{0,30}(?:observed|predicted) .{0,25}trend|hypothetical',text,re.I):
                continue
            if label == 'difference' and re.search(r'\bsignificant (?:\w+ )?difference|\bnull hypothesis',sentence,re.I):
                continue
            if label=='monte_carlo_shuffle' and re.search(r'phase random|ordered|delay|importance|entropy',sentence,re.I):
                continue
            if label=='dispersion' and not re.search(r'(?:compute|estimate|calculate) .{0,24}(?:stddev|std dev|standard deviations)',sentence,re.I):
                continue
            if label=='grouping' and re.search(r'hypothesis testing|independent validation|test for',sentence,re.I):
                continue
            if label=='vapor_deficit' and not re.search(r'(?:derive|calculate|compute|estimate) (?:the )?(?:daily |monthly )?vpd',sentence,re.I):
                continue
            if label=='adjacent_change' and re.search(r'example|hypothesi|forecast|predict|mechanism',sentence,re.I):
                continue
            if label == "flow_network" and re.search(r"topological consistency|consistency metric",text,re.I):
                continue
            add(label, 'action_object', sentence[max(0,min(verb.start(),phrase.start())-10):])
        if re.search(r'\b(?:are|is|were|was) excluded\b',sentence,re.I) and re.search(r'pixels?|records?|observations?',sentence,re.I) and re.search(r'[<>≤≥=]',clause):
            add('filter','action_object',clause)
        if _DECIDE.search(sentence) and _LIMIT.search(clause):
            if re.search(r'(?:\bp\s*[<=>≤≥]|significan|confidence interval)',clause,re.I):
                if not re.search(r'statistic|p value|test result|coefficient|fitted result',inputs,re.I):
                    continue
            if re.search(r'years? (?:of|from)|sample size|resolution|acquisitions?|baselines?|revisit|study area',sentence,re.I):
                continue
            label = 'binary_decision' if len(_LIMIT.findall(clause))>1 else 'bounded_decision'
            add(label,'decision_condition',clause)
    if re.search(r'\b(?:comput\w*|calculat\w*|deriv\w*|define\w*|obtain|convert|formula|redistribute|index|metric|score)\b|计算',text,re.I):
        for label,rhs in _equations(raw):
            add(label,'formula',rhs)
    if re.search(r'\b(?i:calculate|compute|derive|evaluate)\s+(?:the\s+)?[A-Z][A-Z0-9_]{1,10}\s*/\s*[A-Z][A-Z0-9_]{1,10}\b',raw) and not re.search(
            r'\b(?:dataset|product|asset|catalog|api|bands?|sensor|NASA|MODIS|GEE|ESA|USGS|LANDSAT)\b',raw,re.I):
        add('quotient','formula',raw)
    if 'spectral_power' in requirements and re.search(r'\bslope\w*', text, re.I):
        add('ols_trend', 'action_object', text)
    if 'quotient' in requirements and re.search(r'\b(?:total pixels|number of pixels)\b',text,re.I):
        add('count_condition','formula',text)
    if 'coefficient_test' in requirements:
        requirements.pop('bounded_decision',None)
    if 'angle_delta' in requirements:
        requirements.pop('difference',None)
    if 'absolute_difference' in requirements:
        requirements.pop('difference',None)
    if any(re.search(pattern,text,re.I) for pattern in (
            r'\b(?:forecasts?|model) (?:training|inference)|\b(?:twi|tangent|tanβ|empirical cdf|neural nets?)\b',
            r'^(?:hypothetical|implications|limitations?|temporal misalignment|discussion|current assumption|it |we hypothesize)',
            r'\b(?:phase unwrapping|unwrapped phase).{0,40}(?:displacement|velocity)',
            r'\b(?:no significant difference|null hypothesis|statistically significant|test for significance)\b')) and not ('coefficient_test' in requirements or 'bounded_decision' in requirements):
        return {}
    if set(requirements) == {'bounded_decision'} and not (
            re.search(r'\b(?:flag|if|where|reject|only|accept|criterion|criteria|check|keep|valid|gate|falsif\w*|decision)\b',text,re.I)):
        return {}
    return requirements
