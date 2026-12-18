"""Analytic matrix FLOPs for the vanilla model, including local attention."""


def model_cost(config, batch=1, activation_bytes=2, feedback_passes=None):
    c=config
    if c.architecture!='vanilla' or c.variant not in ('baseline','attnres','attnres_scale','skip_scale'):
        return None
    t,d,depth=c.sequence_length,c.width,c.depth
    projections=2*batch*t*depth*(4*d*d + 2*d*c.ffn_width)
    head=2*batch*t*d*c.vocab_size
    w = getattr(c, 'attention_window', 0) or t
    pairs = w*(w+1)//2 + (t-w)*w
    attention=4*batch*d*depth*pairs
    # Native VE uses one 12-input gate per head, scales it by 3, then multiplies and adds the table to V.
    ve_layers = (depth + 1)//2 if c.vanilla_value_embeddings else 0
    ve_flops = batch*t*ve_layers*(2*12*c.heads + c.heads + 2*d)
    ve_parameters = ve_layers*(c.vocab_size*d + 12*c.heads)
    ve_component = {'value_embedding_gate_and_mix': ve_flops} if ve_layers else {}
    expiry_parameters = 0
    if getattr(c, 'writer_expiry', False):
        groups = 2*c.heads
        # Two grouped dot products, RMS, gate arithmetic and two scheduled expirations.
        cost = batch*t*(2*depth*(12*d+9*groups) + 4*d)
        ve_flops += cost
        expiry_parameters = 2*depth*2*(d+groups)
        ve_component['writer_expiry'] = cost
        if c.expiry_horizon_read:
            reads = 2*depth - 1
            read_cost = batch*t*reads*6*d
            expiry_parameters += reads*2*d
            ve_flops += read_cost
            ve_component['expiry_horizon_read'] = read_cost
    frame_parameters = 0
    if c.frame_transport:
        sites = 2*depth
        frame_parameters = 3*sites
        # Two mixed axes, seven row inner products, and two rank-two updates.
        frame_cost = batch*t*sites*(28*d+46)
        if c.writer_expiry:
            # Full-branch RMS plus the grouped permanent projection; the head reads h directly.
            frame_cost += batch*t*(sites*(4*d+2*groups)-4*d)
        ve_component['frame_transport'] = frame_cost
        ve_flops += frame_cost
    if getattr(c, 'mean_flow', False):
        # Gate dot product, bias, delayed and direct writes. No gate on the last FFN.
        extra = batch*t*((2*depth-1)*(7*d+2) + 2*d)
        ve_component['mean_flow'] = extra
        ve_flops += extra
    if getattr(c, 'source_channel', False):
        # One code per input, temporary attention output and completed block.
        # Two reads per block, four iterations of marginal and KL reductions.
        r = 2*depth
        entries = 2*sum(range(2, depth+2))
        extra = batch*t*((r+1)*(2*r+3)*d + entries*(2*d+4*5*r))
        ve_component['source_channel'] = extra
        ve_flops += extra
    forward=projections+head+attention+ve_flops
    post = getattr(c, 'post_fw', False)
    if getattr(c, 'serial_fw', False) or post:
        h, chunk = 4, c.depth_fw_chunk
        k = d // h
        f, rank = (4*k, min(k, 32)) if post else (8*k, min(k, 64))
        controls = (5 if post else 4)*h
        mode = getattr(c, 'fw_adapter_mode', 'online')
        layers = depth if mode == 'depth' else 1
        muon_steps = 0 if mode == 'static' or getattr(c, 'post_fw_inner_optimizer', 'muon') == 'sgd' else 5
        updates = 0 if mode == 'static' else (t-1) // chunk
        adapted = updates*chunk
        one = 2*batch*h*k*f
        use_qo = not getattr(c, 'post_fw_no_qo', False)
        projection = 2*batch*d*d if use_qo else 0
        parts = dict(backbone_projections=projections, vocab_head=head, attention=attention,
                     fw_init=4*h*rank*k*f, fw_controls=2*batch*t*layers*d*controls,
                     fw_q=projection*t*layers, fw_o=projection*t, fw_o_vjp=projection*adapted,
                     fw_read=3*t*layers*one, fw_vjp=4*adapted*layers*one,
                     inner_head_vjp=2*batch*adapted*d*c.vocab_size,
                     inner_mlp_vjp=0 if post else 4*batch*adapted*d*c.ffn_width,
                     fw_muon=3*muon_steps*batch*h*updates*(4*k*k*f + 2*k**3))
        if mode == 'depth':
            # Score and weighted sum on reads, score VJP on writes.
            parts['fw_depth_mix'] = batch*layers*d*(4*t + 2*adapted)
        if getattr(c, 'post_fw_aux_weight', 0.):
            parts['aux_vocab_head'] = head
        forward = sum(parts.values())
        params = h*(2*rank*(k+f) + k*f) + 3*d + k + controls*(d+1)
        if mode == 'depth':
            params += d
        if use_qo:
            params += 2*d*d
        training = 3*forward
        accounting = (f'Matrix FLOPs with {updates} writes and {muon_steps} Muon steps per write. '
                      'Backward estimated at 2x. Excludes elementwise ops, recomputation and outer optimizer.')
        if getattr(c, 'post_fw_adapter', False):
            # Keep both input VJPs through the frozen head. Q and the controls
            # also need input gradients for the trainable adapter input gain.
            training -= 2*(projections+attention) + head + parts['inner_head_vjp']
            accounting += ' Adapter estimate omits frozen backbone backward and frozen head weight gradients.'
        return dict(estimated_forward_flops=forward, estimated_training_flops=training,
                    components_forward=parts, fast_state_elements_per_sequence=3*h*k*f,
                    additional_parameters=params, accounting=accounting)
    if getattr(c, 'depth_fw', False):
        f, chunk = c.depth_fw_hidden, c.depth_fw_chunk
        updates = (t - 1) // chunk
        one = 2*batch*depth*d*f
        rank = min(d, 64)
        parts = dict(backbone_projections=projections, vocab_head=head, attention=attention,
                     fw_init=4*rank*d*f, fw_controls=2*batch*t*depth*d*4,
                     fw_read=3*t*one, fw_vjp=4*chunk*updates*one,
                     inner_head_vjp=2*batch*updates*chunk*d*c.vocab_size,
                     fw_muon=3*5*batch*updates*(4*d*d*f + 2*d**3))
        extra_params = 0
        if c.depth_fw_qo:
            projection = 2*batch*d*d
            parts.update(fw_q=projection*t*depth, fw_o=projection*t,
                         fw_o_vjp=projection*updates*chunk)
            extra_params = 2*d*d
        forward = sum(parts.values())
        return dict(estimated_forward_flops=forward, estimated_training_flops=3*forward,
                    components_forward=parts, fast_state_elements_per_sequence=3*d*f,
                    additional_parameters=2*rank*(d+f) + d*f + 9*d + 4 + extra_params,
                    accounting='Matrix FLOPs including the online VJP and five Muon steps per write. '
                               'Backward estimated at 2x. Excludes elementwise ops, recomputation and outer optimizer.')
    if c.residual_mode != 'vanilla':
        # Matrix-only reference plus residual multiply/add/reduction arithmetic.
        # Normalized mode: target norm (3d-1), target-h (d), HB (5d), hidden norm (3d-1).
        # Coefficient scalar work and sqrt/division are excluded here.
        sites=2*depth
        per_site={'heavy_ball':5*d, 'heavy_ball_rms':8*d-1, 'ngpt_heavy_ball':12*d-2, 'ngpt_hbformer':25*d-6, 'ngpt':9*d-2, 'ngpt_lookahead':29*d-6, 'lookahead_only':7*d}[c.residual_mode]
        if c.ngpt_velocity_mode == 'lookahead_minimal':
            per_site = 9*d - 2  # Normalize h+mu*v (5d-1) and h+F (4d-1).
            if c.normalize_minimal_force:
                per_site += 2*(3*d - 1)  # Default Chord branch pre-norm and the normalized force.
        if c.chord_update_based:
            per_site -= d  # The normalized force enters the split without subtracting h.
        if c.chord_soft_force_tau:
            per_site += 1  # Add tau squared to the row mean square.
        initial=3*d-1
        if c.ngpt_velocity_mode == 'lookahead_geodesic_split':
            # Leading vector arithmetic per token: read 5d, sphere log ~8d,
            # split + EMA 11d, Exp/transport + roundoff projections ~19d.
            per_site=43*d
        if c.residual_mode == 'ngpt_lookahead' and (c.velocity_init == 'projected_h0' or (
                c.velocity_init != 'zero' and c.chord_velocity_geometry != 'ambient')):
            initial += 4*d-1  # v0 tangent projection
        if c.residual_mode == 'heavy_ball_rms' and c.velocity_init == 'token':
            initial += 3*d-1
        if c.residual_mode == 'ngpt_heavy_ball' and c.ngpt_velocity_mode == 'transport_rms':
            # Target norm + projected mixture + speed norm + retraction + transport.
            per_site=25*d-6
            if c.velocity_init == 'token':
                initial += 7*d-2  # initial embedding tangent projection and RMS norm
        gain_parameters = 0
        if c.ngpt_velocity_mode == 'transport_layernorm':
            # Centering (mean + subtract) and per-channel affine gain vs. RMS.
            per_site += 3*d-1
            gain_parameters = d*sites
        projection_parameters = d*d if c.velocity_init == 'projected_h0' else 0
        projection_flops = 2*batch*t*projection_parameters
        residual=batch*t*(sites*per_site+initial) + projection_flops
        embedding_parameters=c.vocab_size*d if c.velocity_init=='token' else 0
        if c.velocity_init == 'token_position':
            residual += batch*t*d  # v0 = token + position
            embedding_parameters = (c.vocab_size+c.sequence_length)*d
        state_bytes = {'ngpt':4, 'lookahead_only':activation_bytes+4}.get(c.residual_mode, 8)
        if c.chord_state_dtype == 'bfloat16':
            state_bytes = 2 if c.residual_mode == 'ngpt' else 4
        scalars_per_site = {'ngpt':1, 'ngpt_hbformer':2, 'ngpt_lookahead':2, 'lookahead_only':1}.get(c.residual_mode, 3)
        if c.ngpt_velocity_mode == 'lookahead_geodesic_split':
            scalars_per_site += 1
        if c.ngpt_velocity_mode == 'ambient_learned_beta':
            gain_parameters += sites - 1
            residual += sites - 1 - batch*t*4*d  # Skip the terminal displacement and EMA.
        if c.chord_component_gates:
            sphere = c.residual_mode == 'ngpt'
            rows = sites if sphere else 4*sites - 3  # mu only at the terminal Euclidean site
            scales = sites if sphere else 2*sites - 1
            gain_parameters += rows*d + scales + (0 if sphere else 2*(sites-1))
            residual += rows*d + batch*t*(sites*(3*d-1) + rows*(2*d+1))
            residual += batch*t*(-sites*d if sphere else (sites-1)*(5*d-2))
        if c.ngpt_velocity_mode == 'lookahead_minimal':
            scalars_per_site = 1  # mu everywhere; beta only where velocity is consumed.
            gain_parameters += sites - 1
            residual += (sites - 1)*(batch*t*(8*d-1) + 1)  # chord EMA and tangent projection
        if c.ngpt_velocity_mode == 'lookahead_axis_write' or c.split_chord_write:
            # Two dot products, multiply the projection by its coefficient,
            # then scale v and add. Mean/division scalar work is excluded.
            residual += batch*t*sites*(6*d-1)
            if c.split_chord_write:
                residual += sites  # parallel minus perpendicular coefficient, shared across tokens
                if c.signed_chord_steps:
                    residual += 6*sites  # two scalar tangent extensions, shared across tokens
            scalars_per_site += 1
        if c.ngpt_velocity_mode == 'lookahead_split_learned_beta':
            gain_parameters += sites - 1  # Final FFN velocity does not reach the logits.
            residual += sites - 1  # 1 - beta, shared across tokens; sigmoid excluded.
        if c.ngpt_velocity_mode == 'lookahead_token_single':
            # Base lookahead already includes mu/alpha biases; terminal FFN omits beta.
            outputs = 3 * sites - 1
            gain_parameters += d * outputs + sites - 1
            residual += batch*t*(sites*(2*d-1) + outputs*(2*d+1))
        if c.chord_six_controls != 'off':
            gain_parameters += 2*(sites - 1)
            # Independent along/across writes require the old velocity and
            # displacement projected onto the new tangent space and one dot ratio.
            split_write = 18*d - 4
            if c.chord_velocity_geometry == 'ambient':
                # Skip projections of v, the chord, and the final mixed velocity.
                split_write -= 3*(4*d - 1)
            elif c.chord_velocity_geometry == 'parallel_transport':
                # h+n, two dot products, then a scaled subtraction per channel.
                split_write += 7*d - 2
            residual += batch*t*(sites - 1)*split_write
            if c.dynamic_chord_controls:
                outputs = 6*sites - 3
                if c.chord_six_controls == 'learned_dynamic':
                    gain_parameters += 3*sites - 1  # terminal layer has no velocity modulation
                    residual += outputs*d  # row scaling of the projection, shared across tokens
                gain_parameters += outputs*d
                residual += batch*t*(sites*(2*d - 1) + outputs*(2*d + 2))
        if c.chord_query_only_lookahead:
            residual += batch*t*depth*(3*d-1)  # Additional shared RMSNorm for K/V.
        if c.chord_velocity_write:
            gain_parameters += sites
            residual += batch*t*sites  # One scalar add per token in the existing velocity coefficient.
        if c.channel_chord_coefficients:
            gain_parameters += (3*sites - 1)*(d - 1)
            # Both (parallel - perpendicular) and (1 - beta) are now vectors.
            residual += (2*sites - 1)*(d - 1)
            # (parallel - perpendicular) * dot(delta, v) / dot(v, v) per token.
            residual += batch*t*sites*(d - 1)
        if c.token_chord_gates:
            gain_parameters += 2*sites
            # RMS(delta), cosine and per-token gate scalings; reuse dot(delta,v) and RMS(v).
            residual += batch*t*sites*(2*d+9) - sites
        if c.token_beta_gate:
            gain_parameters += sites - 1
            # Project the realized chord, compute the two RMS norms and their dot product.
            residual += (sites-1)*(batch*t*(10*d+2)-1)
        history = 0
        depth_mix = 0
        if c.chord_attnres:
            stride = c.attnres_block_layers
            history = (depth - 1) // stride
            if c.chord_history_correction:
                mixed_sites = 2*max(0, depth-stride)
                # A single endpoint needs a learned gain but no score parameters or softmax.
                gain_parameters += mixed_sites + 4*d*max(0, depth-2*stride)
                scored_entries = sum(2*(i//stride) for i in range(2*stride, depth))
                depth_mix = batch*t*d*(7*scored_entries + 2*mixed_sites)
                if c.chord_history_updates:
                    depth_mix += batch*t*d*history  # One subtraction per stored coordinate.
            else:
                gain_parameters += 4*d*max(0, depth-stride)
                entries = sum(2*(1+i//stride) for i in range(stride, depth))
                depth_mix = 7*batch*t*d*entries
            residual += depth_mix
        if c.chord_expiry:
            groups = 2*c.heads
            writers = sites - int(c.chord_expiry_bypass)
            gain_parameters += writers*2*(d+groups) + (sites-1)*2*d
            if c.chord_expiry_bypass:
                # Per token: grouped RMS and two route logits, two messages, four-step sum and two gains.
                residual += batch*t*(writers*(8*d+7*groups) + (sites-1)*7*d)
            else:
                residual += batch*t*(sites*(14*d+9*groups) + (sites-1)*9*d)
        # Reconstruct the attention and FFN output projections once per layer.
        remat_flops = 2*batch*t*depth*d*(d+c.ffn_width) if c.recompute_chord_force else 0
        init_remat_flops = projection_flops if c.chord_state_dtype == 'bfloat16' else 0
        extra_ffn_params = 2*depth*d*(c.ffn_width - 4*d)
        return dict(estimated_forward_flops=forward+residual,
            estimated_training_flops=3*(forward+residual)+remat_flops+init_remat_flops,
            force_recomputation_flops=remat_flops,
            initial_velocity_recomputation_flops=init_remat_flops,
            components_forward=dict(backbone_projections=projections,vocab_head=head,
                attention=attention,residual_arithmetic=residual, **ve_component),
            additional_parameters=scalars_per_site*sites+embedding_parameters+projection_parameters+gain_parameters+extra_ffn_params+ve_parameters,
            **(dict(value_embedding_parameters=ve_parameters) if ve_layers else {}),
            **(dict(depth_attention_forward_flops=depth_mix, endpoint_history_bytes=history*batch*t*d*activation_bytes)
               if c.chord_attnres else {}),
            ffn_intermediate_width=c.ffn_width, additional_ffn_parameters=extra_ffn_params,
            velocity_embedding_parameters=embedding_parameters,
            velocity_projection_parameters=projection_parameters,
            live_residual_state_bytes=state_bytes*batch*t*d,
            accounting='FMA=2; causal attention pairs; residual arithmetic estimate and backward approximated as 2x forward. Includes force and initial-velocity matrix recomputation where enabled. Scalar transcendentals, division, optimizer, copies and other rematerialization excluded. Not hardware-measured FLOPs.',
            memory_note='Live hidden and velocity where used. Additive lookahead uses a backbone-dtype hidden and FP32 velocity. Autograd intermediates, embedding/optimizer bandwidth and allocator peak must be measured.')
    if c.latent_feedback:
        backbone=projections+attention
        fusion=2*batch*t*d*d
        if c.feedback_source=='layers':
            # Query/output GEMMs both backpropagate to their inputs. Bank is
            # detached. Read: norm, scores, depth mix; backward only computes dQ.
            read_forward=8*batch*t*depth*d
            read_backward=6*batch*t*depth*d
            mix_forward=2*fusion+read_forward
            mix_train=6*fusion+read_forward+read_backward
            p=1.85 if feedback_passes is None else feedback_passes
            if p<1:
                raise ValueError('Feedback passes must be >=1')
            extra_mix_train=.85*mix_train if feedback_passes is None else ((p-2)*mix_forward+mix_train if p>1 else 0)
            return dict(estimated_forward_flops=p*backbone+head+(p-1)*mix_forward,
                estimated_training_flops=(p+2)*backbone+3*head+extra_mix_train,
                estimated_evaluation_flops=c.feedback_eval_passes*backbone+head+(c.feedback_eval_passes-1)*mix_forward,
                additional_parameters=2*d*d,expected_training_passes=p,
                detached_layer_bank_bytes=batch*t*depth*d*activation_bytes,
                accounting='FMA=2; detached preliminary passes, final-only head/backbone backward; full-width query/output projections, no K/V projections. Read approximates reductions and excludes softmax/rsqrt scalar costs, other elementwise work, optimizer and recomputation.')
        # P1/P2 mixture expectation unless accounting for a particular update.
        p=1.85 if feedback_passes is None else feedback_passes
        if p<1:
            raise ValueError('Feedback passes must be >=1')
        extra=p-1
        fusion_train=2*extra if feedback_passes is None else (p if p>1 else 0)
        return dict(estimated_forward_flops=p*backbone+head+extra*fusion,
            estimated_training_flops=(p+2)*backbone+3*head+fusion_train*fusion,
            estimated_evaluation_flops=c.feedback_eval_passes*backbone+head+(c.feedback_eval_passes-1)*fusion,
            additional_parameters=d*d, expected_training_passes=p,
            accounting='FMA=2; only final backbone pass and head have backward. Final fusion has weight gradient only (detached input); earlier fusion passes have no backward. Default averages 15% P1 / 85% P2. Excludes elementwise work, optimizer and checkpoint recomputation.')
    if c.variant=='skip_scale':
        # Relative to vanilla's already-present residual adds: one multiply
        # forward; dx multiply plus dscale multiply/reduction in backward.
        sites=2*depth
        extra_forward=sites*batch*t*d
        extra_train=4*extra_forward-sites*d
        return dict(estimated_forward_flops=forward+extra_forward,
            estimated_training_flops=3*forward+extra_train,
            components_forward=dict(backbone_projections=projections,vocab_head=head,
                attention=attention,additional_skip_scale=extra_forward),
            additional_scale_parameters=sites*d,
            accounting='FMA=2; causal attention pairs; backbone backward approximately2x forward. Scale extra FLOPs count forward multiply, dx multiply and dscale multiply/reduction. Excludes other elementwise work, optimizer, copies and recomputation; not measured hardware FLOPs.')
    if c.variant in ('attnres','attnres_scale'):
        history=0;entries=0
        for i in range(depth):
            entries+=history+1
            if i%c.attnres_block_layers==0:history+=1
            entries+=history+1
        entries+=history+1
        scale_elements=(entries-1)*d if c.variant=='attnres_scale' else 0
        scale_forward=batch*t*scale_elements
        mixing=7*batch*t*d*entries+scale_forward
        return dict(estimated_forward_flops=forward+mixing,
            estimated_training_flops=3*(forward+mixing-scale_forward)+5*scale_forward-scale_elements,
            components_forward=dict(backbone_projections=projections,vocab_head=head,
                attention=attention,attnres_norm_score_mix=mixing,additional_value_scale=scale_forward),
            additional_scale_parameters=scale_elements,
            accounting='FMA=2; causal attention pairs; AttnRes approximated7 operations per entry/channel. Original backward approximated2x forward; extra value gate counts forward multiply, coefficient/gated input-gradient multiplies and deterministic gate-gradient multiply/reduction. Excludes scalar softmax/rsqrt, other norms/activations, optimizer, copies and recomputation; not measured hardware FLOPs.',
            final_history_state_bytes=batch*t*d*history*activation_bytes,
            memory_note='History alone excludes saved intermediate banks, gradients and allocator peak; measure full training peak.')
    if c.attention_kernel == 'channel_normalized':
        gate_projection = 2*batch*t*depth*d*d
        channel_denominator = attention//2
        forward += gate_projection + channel_denominator
        ve_component.update(channel_gate_projection=gate_projection, channel_denominator=channel_denominator)
    return dict(estimated_forward_flops=forward,
        estimated_training_flops=3*forward,
        components_forward=dict(backbone_projections=projections,vocab_head=head,
            attention=attention, **ve_component),
        **(dict(value_embedding_parameters=ve_parameters, additional_parameters=ve_parameters+expiry_parameters+frame_parameters) if ve_layers or expiry_parameters or frame_parameters else {}),
        **(dict(additional_parameters=2*d*depth) if getattr(c, 'source_channel', False) else {}),
        **(dict(additional_parameters=(2*depth-1)*(d+1)) if getattr(c, 'mean_flow', False) else {}),
        accounting='FMA=2 FLOPs; allowed attention pairs, not masked dense-kernel execution. Backward approximated as2x consumed forward matrix FLOPs. Excludes softmax/norm/activation/optimizer/recomputation and is not measured hardware FLOPs.',
        memory_note='Actual training peak VRAM must be measured separately.')
