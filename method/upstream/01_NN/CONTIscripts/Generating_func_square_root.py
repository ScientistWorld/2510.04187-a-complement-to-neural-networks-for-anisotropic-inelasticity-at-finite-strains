import jax
import jax.numpy as jnp
from CONTIscripts.helpers import vec2ten
from CONTIscripts.deviator import deviatoric

# Generating function for matrix square root
# See: https://doi.org/10.1016/j.finel.2015.12.002
# split invars
def generating_function_square_root(Avec):
    # Get invars
    A       = vec2ten(Avec)
    devA, _ = deviatoric(A)

    # Tolerances
    epsp = 0.05
    epsr = 0.001

    # Modified invars
    p = jnp.trace( devA @ devA )
    q = 1./3. * jnp.trace( devA @ devA @ devA )
    lamv = jnp.trace(A) / 3.

    # Discriminant
    disc = 0.5 * jnp.power(p, 3) - 27. * jnp.power(q, 2)

    # Outer condition: p < epsp
    condition_outer = p < epsp

    def compute_inner_conditions(_):
        r = 3. * jnp.sqrt(6) * q / jnp.sqrt(jnp.power(p, 3))
        t = jnp.sqrt(2. / 3.) * jnp.sqrt(p)
        condition_middle = jnp.logical_and(r > -1. + epsr, r < 1. - epsr)
        condition_inner = r < -1. + epsr
        return r, t, condition_middle, condition_inner

    def skip_inner_conditions(_):
        r = 0.0  # Default value when r is not calculated
        t = 0.0  # Default value when t is not calculated
        return r, t, False, False

    # Compute values of r, t, and conditions
    r, t, condition_middle, condition_inner = jax.lax.cond(
        condition_outer,
        skip_inner_conditions,
        compute_inner_conditions,
        operand=None
    )

    # Vector with variables
    vars = (p, q, lamv, r, t)  

    # Outer function
    def generating_function_square_root_outer(vars):
        # split variables
        p, q, lamv, _, _ = vars

        # calculate generating function
        G = jnp.sqrt(lamv) * (2.*lamv + 1./lamv/4. * ( p -1./lamv/2. * ( q - 1./lamv/16. * ( jnp.power(p,2.)
                                - 5./lamv/2. * (p*q-7./lamv/10. * ( jnp.power(p,3.)/12. + jnp.power(q,2.)
                                - 3./lamv/4. * (jnp.power(p,2.) * q/2. - 11./lamv/14. * (jnp.power(p,4.) 
                                /32. + p * jnp.power(q,2.) - 13./lamv/8. * (jnp.power(p,3.) * q/2.
                                + jnp.power(q,3.)/3. - 5./lamv/8. * ( jnp.power(p,5.)/120. + jnp.power(p,2.)
                                * jnp.power(q,2.)/2. - 17./lamv/6.
                                * ( jnp.power(p,4.) * q/40. + p*jnp.power(q,3.)/5. - 19./lamv/44. 
                                * ( jnp.power(p,6.)/480. + jnp.power(p,3.) * jnp.power(q,2.)/5.
                                + jnp.power(q,4.)/5. - 7./lamv/4. 
                                * ( jnp.power(p,5.)*q/80. + jnp.power(p,2.) * jnp.power(q,3.)/5.
                                - 23./lamv/26. * ( jnp.power(p,7.)/2240. + jnp.power(p,4.) * jnp.power(q,2.)/16. 
                                + p * jnp.power(q,4.)/5. - 25./lamv/2. 
                                * (jnp.power(p,6.) * q/2240. + jnp.power(p,3.)*jnp.power(q,3.)/84. 
                                + jnp.power(q,5.)/175. 
                                - 27./lamv/80. * ( jnp.power(p,8.)/26880. + jnp.power(p,5.) * jnp.power(q,2.)/140. 
                                + jnp.power(p,2.) * jnp.power(q,4.)/21. 
                                - 29. * q/lamv/24. * ( jnp.power(p,7.)/2240. + jnp.power(p,4.) * jnp.power(q,2.)/56. 
                                + p * jnp.power(q,4.)/35. 
                                - 31. * q/lamv/34. * ( jnp.power(p,6.)/320. + jnp.power(p,3.) * jnp.power(q,2.)/28. 
                                + jnp.power(q,4.)/150. 
                                - 11. * p * q/lamv/4. * ( jnp.power(p,4.)/240. + p * jnp.power(q,2.)/70. 
                                - 35. * q / lamv / 114. 
                                * ( jnp.power(p,3.)/32. + jnp.power(q,2.)/35. - 37. * p * q /lamv/800. 
                                * ( p - 13. * q/lamv/14. )))))))))))))))))))))
        return G
    
    # Middle function == True
    def generating_function_square_root_middle_true(vars):
        # split variables
        _, _, lamv, r, t = vars

        # phi angle
        phi = 1./3. * jnp.arccos( r )

        # eigenvalues
        lam1 = t * jnp.cos( phi )
        lam2 = t * jnp.cos( phi - 2./3. * jnp.pi )
        lam3 = t * jnp.cos( phi + 2./3. * jnp.pi )

        # Generating function
        G = 2./3. * ( jnp.sqrt( jnp.power(lamv+lam1,3) + jnp.power(lamv+lam2,3) + jnp.power(lamv+lam3,3) ) )

        return G
    
    # Middle function == False
    def generating_function_square_root_middle_false_pos(vars):
        # split variables
        _, _, lamv, r, t = vars

        # sr parameter
        sr = 1.

        # calculate s1 and s2
        s1 = jnp.sqrt( -sr * t + lamv )
        s2 = jnp.sqrt( sr * t/2. + lamv )

        # Taylor expansion
        Gr0 = 2./3. * ( jnp.power(s1,3.) + 2. * jnp.power(s2,3.) )
        Gr1 = t/9. * ( s1 + ( sr * t - 4. * lamv )/(4.*s2) )
        Gr2 = t * ( (16.*lamv*sr-13.*t)/(486.*s1) + (71.*jnp.power(t,3.)-sr*24.*jnp.power(t,2.)*lamv
                                                     -480.*jnp.power(lamv,2.)*t
                                                     -sr*512.*jnp.power(lamv,3.)/(15552.*jnp.power(s2,5.))))
        Gr3 = t * ( 56.*s1/2187. + (16.*lamv*sr-17.*jnp.power(t,2.))/(jnp.power(s1,3.)*2916.) 
                   + 1./(2239488.*jnp.power(s2,9.) * (sr*3329.*jnp.power(t,5.)
                    + 8276. * jnp.power(t,4.) * lamv - sr * 10624.*jnp.power(t,3.)*jnp.power(lamv,2.)
                    - 74240. * jnp.power(t,2.) * jnp.power(lamv,3.)
                    - sr * 112640. * t * jnp.power(lamv,4.) - 57344. * jnp.power(lamv,5.))))

        # Generating function
        G = Gr0 + Gr1 * (r+sr) + 1./2. * Gr2 * jnp.power(r+sr,2) + 1./6. * Gr3 * jnp.power(r+sr,3)

        return G
    
    # Middle function == False
    def generating_function_square_root_middle_false_neg(vars):
        # split variables
        _, _, lamv, r, t = vars

        # sr parameter
        sr = -1.

        # calculate s1 and s2
        s1 = jnp.sqrt( -sr * t + lamv )
        s2 = jnp.sqrt( sr * t/2. + lamv )

        # Taylor expansion
        Gr0 = 2./3. * ( jnp.power(s1,3.) + 2. * jnp.power(s2,3.) )
        Gr1 = t/9. * ( s1 + ( sr * t - 4. * lamv )/(4.*s2) )
        Gr2 = t * ( (16.*lamv*sr-13.*t)/(486.*s1) + (71.*jnp.power(t,3.)-sr*24.*jnp.power(t,2.)*lamv
                                                     -480.*jnp.power(lamv,2.)*t
                                                     -sr*512.*jnp.power(lamv,3.)/(15552.*jnp.power(s2,5.))))
        Gr3 = t * ( 56.*s1/2187. + (16.*lamv*sr-17.*jnp.power(t,2.))/(jnp.power(s1,3.)*2916.) 
                   + 1./(2239488.*jnp.power(s2,9.) * (sr*3329.*jnp.power(t,5.)
                    + 8276. * jnp.power(t,4.) * lamv - sr * 10624.*jnp.power(t,3.)*jnp.power(lamv,2.)
                    - 74240. * jnp.power(t,2.) * jnp.power(lamv,3.)
                    - sr * 112640. * t * jnp.power(lamv,4.) - 57344. * jnp.power(lamv,5.))))

        # Generating function
        G = Gr0 + Gr1 * (r+sr) + 1./2. * Gr2 * jnp.power(r+sr,2) + 1./6. * Gr3 * jnp.power(r+sr,3)

        return G    

    # Calculate generating function
    G = jax.lax.cond(
        condition_outer,                                                                # Outer condition: p < epsp
        lambda vars: generating_function_square_root_outer(vars),                       # Outer condition == True
        lambda vars: jax.lax.cond(                                                      # Outer condition == False
            condition_middle,                                                           # Middle condition: r > -1 + epsr && r < 1 - epsr
            lambda vars: generating_function_square_root_middle_true(vars),             # Middle condition == True
            lambda vars: jax.lax.cond(                                                  # Middle condition == False
                condition_inner,                                                        # Inner condition: r < -1 + epsr
                lambda vars: generating_function_square_root_middle_false_pos(vars),    # sr = 1
                lambda vars: generating_function_square_root_middle_false_neg(vars),    # sr = -1
                vars                                                                    # Operands inner condition
            ),
            vars                                                                        # Operands middle condition
        ),
        vars                                                                            # Operands outer condition
    )

    return G