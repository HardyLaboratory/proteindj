class PartialCraftEngine extends DesignEngine {

    PartialCraftEngine(Map params, boolean isBinderMode) {
        super(params, isBinderMode)
    }

    void validateParams() {
        if (!params.pc_binder_chain) {
            throw new IllegalArgumentException("pc_binder_chain is required for ${params.design_mode}: PartialCraft's partial and binder_redesign modes start from an existing binder chain in input_pdb.")
        }
        if (!params.pc_binder_chain.toString().matches(/^[A-Za-z]$/)) {
            throw new IllegalArgumentException("pc_binder_chain must be a single chain identifier, e.g. 'B'. Got '${params.pc_binder_chain}'.")
        }

        if (params.pc_chains) {
            if (!params.pc_chains.toString().matches(/^([A-Za-z]+)(,[A-Za-z]+)*$/)) {
                throw new IllegalArgumentException("pc_chains must be a comma-separated list of chain identifiers, e.g. 'A,B' or 'A'.")
            }
            def targets = params.pc_chains.toString().split(',').collect { it.trim() }
            if (params.pc_binder_chain.toString() in targets) {
                throw new IllegalArgumentException("pc_binder_chain '${params.pc_binder_chain}' is also listed in pc_chains. The binder cannot be a target chain.")
            }
        }

        if (!(params.pc_design_mode in ['partial', 'binder_redesign'])) {
            throw new IllegalArgumentException("pc_design_mode must be 'partial' or 'binder_redesign'. Got '${params.pc_design_mode}'. De novo design is the bindcraft_denovo mode.")
        }

        def expected = ['partialcraft_partial': 'partial',
                        'partialcraft_redesign': 'binder_redesign'][params.design_mode]
        if (expected && params.pc_design_mode != expected) {
            throw new IllegalArgumentException("design_mode '${params.design_mode}' requires pc_design_mode '${expected}', got '${params.pc_design_mode}'. Use -profile ${params.design_mode}.")
        }

        if (params.pc_design_mode == 'partial' && !params.pc_positions) {
            throw new IllegalArgumentException("pc_positions is required for pc_design_mode 'partial': it names the binder residue ranges held at their input coordinates.")
        }
        if (params.pc_positions && !params.pc_positions.toString().matches(/^\s*[A-Za-z]?\d+(-\d+)?(\s*,\s*[A-Za-z]?\d+(-\d+)?)*\s*$/)) {
            throw new IllegalArgumentException("pc_positions format invalid. Acceptable: '5-20,45-60' or '5-20,45'. Got '${params.pc_positions}'.")
        }

        // PartialCraft reads these only on the partial-hallucination path and refuses them
        // elsewhere rather than ignoring them: an ignored key leaves the trajectory on the
        // defaults, which still completes and writes plausible results for a different
        // experiment. Caught here so the launch fails, not a task already holding a GPU.
        if (params.pc_design_mode != 'partial') {
            def offenders = ['pc_region_lengths', 'pc_length_adjustments', 'pc_terminal_extensions',
                             'pc_mask_rebuilt_region', 'pc_target_fixed_positions',
                             'pc_target_crop_pos'].findAll { params[it] }
            if (offenders) {
                throw new IllegalArgumentException("${offenders.join(', ')} ${offenders.size() == 1 ? 'is' : 'are'} read only when pc_design_mode is 'partial', and pc_design_mode is '${params.pc_design_mode}'. Drop them, or switch to 'partial'.")
            }
        }

        // pc_region_lengths gives each variable region's length outright; the other two give
        // deltas from the input. The two spellings count the regions differently, so a run
        // setting both describes two different binders and PartialCraft refuses it.
        if (params.pc_region_lengths) {
            def also = ['pc_length_adjustments', 'pc_terminal_extensions'].findAll { params[it] }
            if (also) {
                throw new IllegalArgumentException("pc_region_lengths cannot be combined with ${also.join(' or ')}. pc_region_lengths states the length of every variable region, so it replaces both; drop the other.")
            }
            if (params.pc_region_lengths.toString().replaceAll(/[\[\]\s]/, '').isEmpty()) {
                throw new IllegalArgumentException("pc_region_lengths must name every variable region pc_positions leaves, e.g. '[\"10-20\", 30]'. Omit it to leave them all unchanged.")
            }
        }

        ['pc_region_lengths', 'pc_length_adjustments', 'pc_terminal_extensions'].each { name ->
            def value = params[name]
            if (value && !value.toString().trim().startsWith('[')) {
                throw new IllegalArgumentException("${name} must be a JSON array, e.g. '[0, 0, 3]'. Got '${value}'.")
            }
        }

        if (params.pc_terminal_extensions && params.pc_mask_rebuilt_region) {
            def ext = params.pc_terminal_extensions.toString()
            if (ext.replaceAll(/[^0-9]/, '').replaceAll('0', '').isEmpty()) {
                throw new IllegalArgumentException("pc_mask_rebuilt_region with pc_terminal_extensions '[0, 0]' leaves nothing to rebuild: one array feeds both the template input and the distogram target, so the mask covers the whole rebuilt window.")
            }
        }

        if (params.pc_loss_objective && !(params.pc_loss_objective in ['iptm', 'ipsae', 'actifptm'])) {
            throw new IllegalArgumentException("pc_loss_objective must be 'iptm', 'ipsae' or 'actifptm'. Got '${params.pc_loss_objective}'.")
        }

        if (params.pc_target_crop_pos && !params.pc_target_crop_pos.toString().matches(Utils.RESIDUE_SPEC_REGEX)) {
            throw new IllegalArgumentException("pc_target_crop_pos format invalid. Acceptable: 'A56' or 'A50-60'.")
        }

        def hotspot = params.hotspot_residues
        if (hotspot && !hotspot.matches(Utils.RESIDUE_SPEC_REGEX)) {
            throw new IllegalArgumentException("hotspot_residues format invalid. Acceptable: 'A10,A12-15,B' (chain identifier is required).")
        }

        if (params.pc_advanced_json && !new File(params.pc_advanced_json.toString()).exists()) {
            throw new FileNotFoundException("Advanced settings JSON file not found at path: ${params.pc_advanced_json}. Please ensure the file exists and the path is correct.")
        }
    }

    List<String> startupMessages() {
        def messages = ["Using PartialCraft in '${params.pc_design_mode}' mode with the following design parameters:"]
        messages << "* Existing binder chain = ${params.pc_binder_chain}"
        messages << "* Target chains = ${params.pc_chains ?: 'auto-detected from input_pdb'}"
        if (params.pc_positions) {
            messages << "* Fixed binder positions = ${params.pc_positions}"
        }
        if (params.pc_region_lengths) {
            messages << "* Region lengths = ${params.pc_region_lengths}"
        }
        if (params.pc_terminal_extensions) {
            messages << "* Terminal extensions = ${params.pc_terminal_extensions}"
        }
        if (params.pc_length_adjustments) {
            messages << "* Length adjustments = ${params.pc_length_adjustments}"
        }
        if (params.pc_mask_rebuilt_region) {
            messages << "* Rebuilt region masked, so the design is not templated on the input"
        }
        if (params.hotspot_residues) {
            messages << "* Target hotspots = ${params.hotspot_residues}"
        }
        if (params.pc_loss_objective) {
            messages << "* Interface objective driven = ${params.pc_loss_objective}"
        }
        if (params.pc_fix_interface_residues) {
            messages << "* Motif held through downstream sequence design"
        }
        return messages
    }

    List<String> collectInputFiles() {
        def inputs = [params.input_pdb]
        if (params.pc_advanced_json) {
            inputs << params.pc_advanced_json
        }
        return inputs
    }

    String advancedSettingsRelativePath() {
        return 'default_4stage_multimer.json'
    }
}
